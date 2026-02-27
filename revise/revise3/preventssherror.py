import requests
from functools import wraps

def prevent_ssl_error():
    original_request = requests.Session.request

    @wraps(original_request)
    def new_request(self, method, url, **kwargs):
        if 'verify' not in kwargs:
            kwargs['verify'] = False
        return original_request(self, method, url, **kwargs)

    requests.Session.request = new_request