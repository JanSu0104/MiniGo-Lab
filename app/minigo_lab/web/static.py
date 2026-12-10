"""Serve only the three local front-end assets, never a requested filesystem path."""
from minigo_lab.paths import WEB_ASSETS

FILES={
    "/":("index.html","text/html; charset=utf-8"),
    "/assets/style.css":("style.css","text/css; charset=utf-8"),
    "/assets/app.js":("app.js","application/javascript; charset=utf-8"),
}

def asset(path,key):
    entry=FILES.get(path)
    if entry is None:return None
    filename,kind=entry
    body=(WEB_ASSETS/filename).read_bytes()
    if path=="/":
        body=body.replace(b"__MINIGO_REQUEST_KEY__",key.encode("ascii"))
    return body,kind
