"""The FastAPI application this process serves, whichever edition built it.

Every edition builds its app through ``AICtrlNetApp.get_app()`` (Community's
``create_app``, Business's ``create_business_app``, Enterprise's
``create_enterprise_app``), which records it here. Code that needs the routes the
process really serves (the system manifest) reads them from this app rather than
importing a router module by name: Business and Enterprise assemble their routes
inside their app classes, so no single router module holds them.
"""

from typing import Optional

from fastapi import FastAPI

_app: Optional[FastAPI] = None


def set_serving_app(app: FastAPI) -> None:
    global _app
    _app = app


def get_serving_app() -> Optional[FastAPI]:
    return _app
