from fastapi import APIRouter

from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_learning import router as learning_router

api_router = APIRouter()


@api_router.get("/health")
async def health_check():
    return {"status": "ok", "service": "ai-personal-notes-rag"}


api_router.include_router(chat_router, prefix="/chat", tags=["chat"])
api_router.include_router(documents_router, prefix="/documents", tags=["documents"])
api_router.include_router(learning_router, prefix="/learning", tags=["learning"])
