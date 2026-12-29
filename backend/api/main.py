"""SupportIQ HTTP entry point. Keep backend/main.py for the CLI."""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.api.http_protection import HTTPProtectionMiddleware
from backend.api.security import APISettings, AdmissionController, load_api_settings

from backend.api.schemas import (
    HealthResponse,
    InvalidRequestResponse,
    RootResponse,
    ServiceInfoResponse,
)


def create_app(settings: APISettings | None = None) -> FastAPI:
    settings = load_api_settings() if settings is None else settings
    app = FastAPI(
        title="SupportIQ API",
        description="Customer support assistance with mandatory human approval.",
        version="1.0.0",
        debug=False,
    )

    app.state.api_settings = settings
    app.state.admission = AdmissionController(settings)
    app.add_middleware(HTTPProtectionMiddleware, max_body_bytes=settings.max_body_bytes,
                       body_timeout_seconds=settings.body_timeout_seconds)
    # Added last so CORS wraps the body guard and its error responses.
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins),
                       allow_credentials=False, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-API-Key"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # Do not return or log raw input, field names, or exception details.
        return JSONResponse(
            status_code=422,
            content=InvalidRequestResponse().model_dump(mode="json"),
        )

    @app.get("/", response_model=RootResponse, tags=["System"])
    def root() -> RootResponse:
        return RootResponse()

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        # Liveness only: deliberately no model or external-service calls.
        return HealthResponse()

    @app.get(
        "/api/v1/info",
        response_model=ServiceInfoResponse,
        tags=["System"],
    )
    def service_info() -> ServiceInfoResponse:
        return ServiceInfoResponse()

    from backend.api.service_routes import router

    from backend.api.ticket_routes import router as ticket_router

    app.include_router(router)
    from backend.api.review_routes import router as review_router

    app.include_router(ticket_router)
    app.include_router(review_router)
    return app


app = create_app()
