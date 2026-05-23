import logging
import time

from fastapi import Request
from starlette.middleware.base import (
    BaseHTTPMiddleware
)

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("capstone.api")


class MonitoringMiddleware(
    BaseHTTPMiddleware
):

    async def dispatch(
        self,
        request: Request,
        call_next
    ):

        start_time = time.perf_counter()

        response = await call_next(request)

        latency_ms = (
            time.perf_counter()
            - start_time
        ) * 1000

        logger.info(
            f"{request.method} "
            f"{request.url.path} "
            f"{latency_ms:.1f}ms"
        )

        response.headers[
            "X-Response-Time-ms"
        ] = f"{latency_ms:.1f}"

        return response