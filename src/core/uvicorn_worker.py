"""The gunicorn worker for every edition: uvicorn's, with its proxy-header handling off.

uvicorn.workers.UvicornWorker never passes proxy_headers, so uvicorn's default (on) applied,
trusting gunicorn's --forwarded-allow-ips; with "*" uvicorn 0.25.0 took the leftmost,
caller-written X-Forwarded-For entry as the client. middleware.trusted_proxy sets the client
instead. Start lines use ``-k core.uvicorn_worker.TrustedProxyUvicornWorker``.
"""

from uvicorn.workers import UvicornWorker


class TrustedProxyUvicornWorker(UvicornWorker):
    CONFIG_KWARGS = {**UvicornWorker.CONFIG_KWARGS, "proxy_headers": False}
