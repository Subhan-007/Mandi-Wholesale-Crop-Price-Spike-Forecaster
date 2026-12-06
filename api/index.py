import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
os.chdir(ROOT_DIR)

from app import app

_orig_wsgi = app.wsgi_app


def _vercel_wsgi(environ, start_response):
    path = environ.get("PATH_INFO", "")
    for prefix in ("/api/index.py", "/api/index"):
        if path == prefix:
            environ["PATH_INFO"] = "/"
            break
        if path.startswith(prefix + "/"):
            environ["PATH_INFO"] = path[len(prefix):]
            break
    if not environ.get("PATH_INFO"):
        environ["PATH_INFO"] = "/"
    return _orig_wsgi(environ, start_response)


app.wsgi_app = _vercel_wsgi