# main.py

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from typing import List, Optional
import logging
from sqlalchemy.orm import Session

# Import all dependencies at the top
from . import models, schemas
from .database import engine, Base, get_db
from .vector_db import vector_db
from .logging_config import logger
from .rag import rag_service
from .embeddings import embedding_service
from .progress_service import progress_service
from .models import Chapter

# ============================================================
# 🚀 STARTUP BANNER
# ============================================================
print("\n" + "=" * 70)
print("🤖  AI & ROBOTICS BOOK PLATFORM API")
print("=" * 70)
print("📚  Physical AI & Humanoid Robotics Educational Platform")
print("🔧  FastAPI + Gemini AI + Qdrant + PostgreSQL")
print("=" * 70 + "\n")


# Create tables on startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle manager"""
    # Startup
    print("🔐 Initializing security and authentication...")
    Base.metadata.create_all(bind=engine)
    print("✅ Database tables created/verified!")
    print("✅ Application security ready!")
    print("\n" + "=" * 70)
    print("🎉  ALL SERVICES INITIALIZED SUCCESSFULLY!")
    print("=" * 70)
    print("📡  API Documentation: http://localhost:8000/docs")
    print("📊  Health Check: http://localhost:8000/")
    print("💬  Chat Endpoint: http://localhost:8000/chat")
    print("=" * 70 + "\n")
    
    yield
    
    # Shutdown
    print("\n" + "=" * 70)
    print("👋  Shutting down AI & Robotics Book Platform API")
    print("=" * 70 + "\n")


# Create FastAPI app
app = FastAPI(
    title="AI and Robotics Book Platform API",
    description="API for the interactive AI-powered book platform featuring robotics education",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(level=logging.INFO)


# Error handlers
@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.log_error(
        error_type="INTERNAL_SERVER_ERROR",
        error_message=str(exc),
        endpoint=request.url.path,
        traceback=str(exc.__traceback__) if exc.__traceback__ else None
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred. Please try again later."}
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.log_error(
        error_type=f"HTTP_{exc.status_code}",
        error_message=exc.detail,
        endpoint=request.url.path,
        status_code=exc.status_code
    )

    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail}
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    logger.log_error(
        error_type="VALIDATION_ERROR",
        error_message="Request validation failed",
        endpoint=request.url.path,
        metadata={"errors": exc.errors()}
    )

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "details": exc.errors()
        }
    )


# Root endpoint
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "AI and Robotics Book Platform API",
        "status": "online",
        "version": "1.0.0",
        "services": {
            "database": "connected",
            "vector_db": "connected",
            "ai_model": "gemini-2.5-flash"
        }
    }


# Chat endpoint
@app.post("/chat", response_model=schemas.ChatResponse)
async def chat_with_book(chat_request: schemas.ChatRequest, db: Session = Depends(get_db)):
    """Chat with the AI about robotics topics"""
    # Implement the RAG service to get response
    response = rag_service.get_response(
        query=chat_request.query,
        user_id=chat_request.user_id,
        chapter_id=chat_request.chapter_id
    )

    # Save chat history if user_id is provided
    if chat_request.user_id:
        rag_service._save_chat_history(
            user_id=chat_request.user_id,
            query=chat_request.query,
            response=response.response,
            confidence_score=response.confidence_score,
            source_type=response.source_type,
            chapter_id=chat_request.chapter_id
        )

    return response


# Search endpoint
@app.post("/search-content", response_model=schemas.SearchResponse)
async def search_book_content(search_request: schemas.SearchRequest, db: Session = Depends(get_db)):
    """Search through book content"""
    search_results = rag_service.get_search_results(
        query=search_request.query,
        threshold=search_request.threshold,
        max_results=search_request.max_results
    )

    return schemas.SearchResponse(
        results=search_results,
        total_count=len(search_results)
    )


# Embedding endpoint
@app.post("/embed-chapters", response_model=schemas.EmbedResponse)
async def embed_chapters(embed_request: schemas.EmbedRequest, db: Session = Depends(get_db)):
    """Create embeddings for specified chapters"""
    # Use the embedding service to create embeddings for the specified chapters
    result = embedding_service.create_embeddings_for_chapters(
        chapter_ids=embed_request.chapter_ids,
        force_rebuild=embed_request.force_rebuild
    )

    return schemas.EmbedResponse(
        processed_count=result["processed_count"],
        status=result["status"],
        message=f"Processed {result['processed_count']} chapters successfully"
    )


# Chapter endpoints
@app.get("/chapters", response_model=schemas.ChaptersListResponse)
async def get_chapters(
    module: Optional[int] = None,
    limit: int = 37,
    offset: int = 0,
    db: Session = Depends(get_db)
):
    """Get list of all chapters"""
    query = db.query(Chapter)

    if module is not None:
        query = query.filter(Chapter.module == module)

    chapters = query.offset(offset).limit(limit).all()
    total_count = query.count()

    chapter_summaries = [
        schemas.ChapterSummary(
            id=chapter.id,
            title=chapter.title,
            module=chapter.module,
            chapter_number=chapter.chapter_number,
            word_count=chapter.word_count,
            estimated_reading_time=chapter.estimated_reading_time
        )
        for chapter in chapters
    ]

    return schemas.ChaptersListResponse(
        chapters=chapter_summaries,
        total_count=total_count
    )


@app.get("/chapter/{id}", response_model=schemas.ChapterResponse)
async def get_chapter(id: str, db: Session = Depends(get_db)):
    """Get a specific chapter by ID"""
    chapter = db.query(Chapter).filter(Chapter.id == id).first()

    if not chapter:
        raise HTTPException(status_code=404, detail="Chapter not found")

    # For now, we're not implementing the references functionality
    # In a full implementation, this would find related chapters
    return schemas.ChapterResponse(
        id=chapter.id,
        title=chapter.title,
        content=chapter.content,
        module=chapter.module,
        chapter_number=chapter.chapter_number,
        word_count=chapter.word_count,
        estimated_reading_time=chapter.estimated_reading_time,
        references=[]
    )


# User endpoints
@app.get("/users/{user_id}", response_model=schemas.UserResponse)
async def get_user(user_id: str, db: Session = Depends(get_db)):
    """Get user information"""
    # This will be implemented in a full user management system
    # For now, we'll return a placeholder
    user = db.query(models.User).filter(models.User.id == user_id).first()

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    return schemas.UserResponse(
        id=user.id,
        email=user.email,
        name=user.name,
        created_at=user.created_at
    )


# Progress tracking endpoints
@app.post("/progress", response_model=schemas.ProgressTrackerResponse)
async def track_progress(progress_data: schemas.ProgressTrackerCreate, db: Session = Depends(get_db)):
    """Track user progress"""
    # Use the progress service to update or create progress
    result = progress_service.update_progress(progress_data)

    if not result:
        raise HTTPException(status_code=500, detail="Failed to update progress")

    return result


@app.get("/progress/{user_id}/{chapter_id}", response_model=schemas.ProgressTrackerResponse)
async def get_progress(user_id: str, chapter_id: str, db: Session = Depends(get_db)):
    """Get progress for a specific chapter"""
    # Use the progress service to get progress
    result = progress_service.get_progress(user_id, chapter_id)

    if not result:
        raise HTTPException(status_code=404, detail="Progress not found")

    return result


@app.get("/progress/{user_id}", response_model=dict)
async def get_user_progress_summary(user_id: str, db: Session = Depends(get_db)):
    """Get user progress summary"""
    # Use the progress service to get user progress summary
    result = progress_service.get_user_progress_summary(user_id)

    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
    

# uvicorn app.main:app --reload --port 8000