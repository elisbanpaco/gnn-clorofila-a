# Consulta Sentinel-2 L2A en Copernicus y conserva los productos SAFE originales en ZIP.
from collections import Counter
import calendar
from datetime import date, timedelta
from importlib import import_module
import json
from uuid import UUID

from shapely.geometry import shape

from gnn_platform.shared.storage import write_json
from gnn_platform.shared.validation import safe_name

validate_product = import_module('03_validacion').validate_product
CopernicusAuth = import_module('01_autenticacion').CopernicusAuth
CATALOG = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
DOWNLOAD = 'https://download.dataspace.copernicus.eu/odata/v1/Products'


def satellite_intervals(dataset):
    settings = dataset['satellite']
    first, last = settings['start_date'], settings['end_date']
    if date.fromisoformat(first) > date.fromisoformat(last):
        raise ValueError('Periodo satelital invertido.')
    month = date.fromisoformat(first).replace(day=1)
    while month.isoformat() <= last:
        month_end = date(month.year, month.month, calendar.monthrange(month.year, month.month)[1]).isoformat()
        yield {'collection': 'sentinel-2-l2a', 'start': max(first, month.isoformat()), 'end': min(last, month_end)}
        month = date(month.year + (month.month == 12), month.month % 12 + 1, 1)


def search_products(client, aoi, start, end, cloud_percent, max_items):
    until = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
    polygon = shape(aoi).wkt
    query = ("Collection/Name eq 'SENTINEL-2' and "
             "Attributes/OData.CSC.StringAttribute/any(a:a/Name eq 'productType' and a/OData.CSC.StringAttribute/Value eq 'S2MSI2A') and "
             f"ContentDate/Start ge {start}T00:00:00Z and ContentDate/Start lt {until}T00:00:00Z and "
             f"OData.CSC.Intersects(area=geography'SRID=4326;{polygon}') and "
             f"Attributes/OData.CSC.DoubleAttribute/any(a:a/Name eq 'cloudCover' and a/OData.CSC.DoubleAttribute/Value le {float(cloud_percent)})")
    url, kwargs = CATALOG, {'params': {'$filter': query, '$top': 1000, '$orderby': 'ContentDate/Start,Id', '$expand': 'Attributes'}}
    items, visited = {}, set()
    while url:
        if url in visited:
            raise ValueError('Paginación Copernicus circular.')
        visited.add(url)
        page = client.json('GET', url, **kwargs)
        for product in page['value']:
            UUID(product['Id'])
            if '_MSIL2A_' not in product['Name'] or not start <= product['ContentDate']['Start'][:10] <= end:
                raise ValueError('Producto fuera del nivel o periodo solicitado.')
            items[product['Id']] = product
            if len(items) > max_items:
                raise ValueError('Límite de catálogo excedido; revisar max_catalog_items o reducir fechas.')
        url = page.get('@odata.nextLink') or page.get('@OData.nextLink')
        if url and not url.startswith(CATALOG + '?'):
            raise ValueError('Paginación fuera del catálogo Copernicus.')
        kwargs = {}
    products = sorted(items.values(), key=lambda p: (p['ContentDate']['Start'], p['Id']))
    counts = Counter(p['ContentDate']['Start'][:7] for p in products)
    month, coverage = date.fromisoformat(start).replace(day=1), {}
    while month.isoformat()[:7] <= end[:7]:
        key = month.isoformat()[:7]
        coverage[key] = counts[key]
        month = date(month.year + (month.month == 12), month.month % 12 + 1, 1)
    return {'products': products, 'scene_count_by_month': coverage, 'pixel_quality_evaluated': False}


def catalog_request(collection, aoi, start, end, options, max_items):
    return {'provider': 'Copernicus Data Space', 'endpoint': CATALOG, 'collection': collection,
            'product_type': 'S2MSI2A', 'aoi': aoi, 'start': start, 'end': end,
            'max_scene_cloud_percent': options['max_scene_cloud_percent'], 'max_items': max_items}


def catalog_relative_path(collection, start, end):
    return f'satellite/copernicus/{collection}/{start[:4]}/{start[5:7]}/{start}_{end}/items.json'


def run_catalogs(context, client, store):
    saved = []
    options = context.dataset['satellite']
    for job in satellite_intervals(context.dataset):
        first, last = job['start'], job['end']
        print(f'  Catálogo Sentinel-2 L2A: {first} a {last}', flush=True)
        request = catalog_request(job['collection'], context.aoi, first, last, options, context.max_items)
        path = store.obtain(catalog_relative_path(job['collection'], first, last), request,
                            lambda p: write_json(p, search_products(client, context.aoi, first, last,
                                                                 options['max_scene_cloud_percent'], context.max_items)))
        saved.append(str(path))
    return saved


def run_assets(context, client, store):
    products = {}
    settings = context.dataset['satellite']
    for job in satellite_intervals(context.dataset):
        request = catalog_request(job['collection'], context.aoi, job['start'], job['end'], settings, context.max_items)
        path = store.cached(catalog_relative_path(job['collection'], job['start'], job['end']), request)
        if path is None:
            raise ValueError('Falta el catálogo de Copernicus; ejecutar run_catalogs primero.')
        for product in json.loads(path.read_text())['products']:
            products[product['Id']] = product
    if len(products) > context.max_scenes:
        raise ValueError(f'Hay {len(products)} productos; revisar max_download_scenes antes de descargarlos.')
    auth, saved = CopernicusAuth(client), []
    for product in products.values():
        identifier = str(UUID(product['Id']))
        name = safe_name(product['Name'])
        if product.get('Online') is False:
            raise ValueError(f'Producto no disponible en línea: {name}.')
        request = {'provider': 'Copernicus Data Space', 'product': product, 'format': 'SAFE ZIP'}
        acquired = date.fromisoformat(product['ContentDate']['Start'][:10])
        relative = f'satellite/copernicus/sentinel-2-l2a/{acquired.year}/{acquired.month:02d}/{name}.zip'
        def writer(path):
            client.download(f'{DOWNLOAD}({identifier})/$value', path, headers=auth.headers())
        saved.append(str(store.obtain(relative, request, writer,
                                     lambda p: validate_product(p, product))))
    return saved
