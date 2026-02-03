from fastapi import APIRouter

from app.api.routes import items, login, private, users, utils, onboard, rag
from app.core.config import settings

api_router = APIRouter()
api_router.include_router(login.router)
api_router.include_router(users.router)
api_router.include_router(utils.router)
api_router.include_router(items.router)
api_router.include_router(onboard.router)
api_router.include_router(rag.router, prefix="/rag", tags=["rag"])

if settings.ENVIRONMENT == "local":
    api_router.include_router(private.router)
