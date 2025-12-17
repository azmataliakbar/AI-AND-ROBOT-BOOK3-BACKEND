from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


# Chapter-related schemas
class ChapterSummary(BaseModel):
    id: str
    title: str
    module: int = Field(ge=1, le=4)
    chapter_number: int = Field(ge=1)
    word_count: Optional[int] = None
    estimated_reading_time: Optional[int] = None

    class Config:
        from_attributes = True


class ChapterResponse(ChapterSummary):
    content: str
    references: Optional[List[ChapterSummary]] = []


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    user_id: Optional[str] = None
    chapter_id: Optional[str] = None


class Reference(BaseModel):
    chapter_id: str
    chapter_title: str
    section: str


class ChatResponse(BaseModel):
    response: str = Field(min_length=1)
    confidence_score: float = Field(ge=0.0, le=1.0)
    source_type: str  # vector, fallback, mixed
    references: Optional[List[Reference]] = []
    query_time_ms: Optional[int] = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=20)
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class SearchResult(BaseModel):
    chapter_id: str
    chapter_title: str
    content_snippet: str
    similarity_score: float = Field(ge=0.0, le=1.0)


class SearchResponse(BaseModel):
    results: List[SearchResult]
    total_count: int
    query_time_ms: Optional[int] = None


class EmbedRequest(BaseModel):
    chapter_ids: List[str]
    force_rebuild: bool = False


class EmbedResponse(BaseModel):
    processed_count: int
    status: str  # success, partial, error
    message: Optional[str] = None


class ChaptersListResponse(BaseModel):
    chapters: List[ChapterSummary]
    total_count: int
    query_time_ms: Optional[int] = None


class ErrorResponse(BaseModel):
    error: str
    message: str
    details: Optional[dict] = None


# User and Progress schemas
class UserCreate(BaseModel):
    email: str
    name: str = Field(min_length=1, max_length=100)


class UserResponse(BaseModel):
    id: str
    email: str
    name: str
    created_at: datetime

    class Config:
        from_attributes = True


class ProgressTrackerCreate(BaseModel):
    user_id: str
    chapter_id: str
    completion_percentage: float = Field(ge=0.0, le=100.0)
    last_read_position: int = Field(ge=0)
    time_spent: int = Field(ge=0)


class ProgressTrackerResponse(BaseModel):
    id: str
    user_id: str
    chapter_id: str
    completion_percentage: float
    last_read_position: int
    time_spent: int
    completed_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True