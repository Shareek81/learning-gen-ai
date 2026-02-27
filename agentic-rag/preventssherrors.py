import requests
from functools import wraps
import warnings
import ssl

def prevent_ssl_error():
    ssl._create_default_https_context = ssl._create_unverified_context
    original_request = requests.Session.request

    @wraps(original_request)
    def new_request(self, method, url, **kwargs):
        if 'verify' not in kwargs:
            kwargs['verify'] = False
        return original_request(self, method, url, **kwargs)

    requests.Session.request = new_request
    warnings.filterwarnings("ignore")