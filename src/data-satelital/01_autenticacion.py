# Carga las credenciales locales y renueva el token temporal de Copernicus.
import os
from pathlib import Path
from time import monotonic

from dotenv import load_dotenv

TOKEN_URL = 'https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token'


class CopernicusAuth:
    def __init__(self, client):
        load_dotenv(Path(__file__).resolve().parents[2] / '.env')
        self.client = client
        self.token = None
        self.expires_at = 0

    def headers(self):
        if monotonic() >= self.expires_at:
            username, password = os.environ.get('COP_USER'), os.environ.get('COP_PASS')
            if not username or not password:
                raise ValueError('Definir COP_USER y COP_PASS en el .env local.')
            payload = {'client_id': 'cdse-public', 'grant_type': 'password',
                       'username': username, 'password': password}
            if os.environ.get('COP_TOTP'):
                payload['totp'] = os.environ['COP_TOTP']
            result = self.client.json('POST', TOKEN_URL, data=payload)
            self.token = result['access_token']
            self.expires_at = monotonic() + max(0, float(result['expires_in']) - 60)
        return {'Authorization': f'Bearer {self.token}'}
