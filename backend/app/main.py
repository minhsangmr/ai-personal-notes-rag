from fastapi import FastAPI

from app.core.config import settings
from app.api import api_router

app = FastAPI(title=settings.APP_NAME)

app.include_router(api_router, prefix=settings.API_PREFIX)