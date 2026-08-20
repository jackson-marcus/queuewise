"""FastAPI application factory."""

from __future__ import annotations

import logging

from fastapi import FastAPI

from queuewise import __version__
from queuewise.api.routes import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app() -> FastAPI:
    app = FastAPI(
        title="queuewise",
        description="Contact-center operations: hourly arrival forecasting, Erlang-C staffing requirements, and a discrete-event simulator that validates service levels before a schedule ships.",
        version=__version__,
    )
    app.include_router(router)
    return app


app = create_app()
