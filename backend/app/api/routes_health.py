from __future__ import annotations

from fastapi import APIRouter, Request

from app.models import HealthResponse

router = APIRouter()


@router.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    google_auth = "connected" if request.app.state.google_auth_ok else "needs_auth"
    return HealthResponse(status="ok", google_auth=google_auth)
