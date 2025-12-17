from typing import List, Dict, Any, Optional
from .embeddings import embedding_service
from .gemini_client import gemini_client
from .models import Chapter, ChatHistory
from .database import SessionLocal
from .schemas import ChatResponse, Reference, SearchResult
from sqlalchemy.orm import Session
import logging
from datetime import datetime
from time import perf_counter
from .logging_config import logger as structured_logger

logger = logging.getLogger(__name__)


class RAGService:
    def __init__(self):
        self.embedding_service = embedding_service
        self.gemini_client = gemini_client

    def get_response(self, query: str, user_id: Optional[str] = None, chapter_id: Optional[str] = None,
                    threshold: float = 0.7, max_results: int = 5) -> ChatResponse:
        """
        Get response using two-tier RAG approach:
        1. Tier 1: Search vector database for relevant content
        2. Tier 2: If no relevant content found, use Gemini directly with broader context
        """
        start_time = perf_counter()

        try:
            # Log the incoming query
            structured_logger.info(
                "chat_request_received",
                user_id=user_id,
                query=query[:100] + "..." if len(query) > 100 else query,
                execution_time=None
            )

            # Tier 1: Vector search
            vector_start_time = perf_counter()
            vector_results = self.embedding_service.search_similar_content(
                query=query,
                threshold=threshold,
                limit=max_results
            )
            vector_search_time = perf_counter() - vector_start_time

            if vector_results:
                # Use vector results to create context for Gemini
                context_snippets = [result["content"] for result in vector_results]
                context = " ".join(context_snippets)

                # Get response from Gemini with context
                gemini_start_time = perf_counter()
                gemini_response = self.gemini_client.chat_with_context(
                    message=query,
                    context=context
                )
                gemini_time = perf_counter() - gemini_start_time

                # Prepare references from vector search results
                references = [
                    Reference(
                        chapter_id=result["chapter_id"],
                        chapter_title=self._get_chapter_title(result["chapter_id"]),
                        section=result["section_id"]
                    )
                    for result in vector_results
                ]

                total_time = perf_counter() - start_time
                query_time_ms = int(total_time * 1000)

                # Log successful response
                structured_logger.log_chat_interaction(
                    user_id=user_id or "anonymous",
                    query=query[:100] + "..." if len(query) > 100 else query,
                    response=gemini_response["response"][:200] + "..." if len(gemini_response["response"]) > 200 else gemini_response["response"],
                    confidence_score=gemini_response["confidence"],
                    execution_time=query_time_ms,
                    source_type="vector",
                    chapter_id=chapter_id
                )

                return ChatResponse(
                    response=gemini_response["response"],
                    confidence_score=gemini_response["confidence"],
                    source_type="vector",
                    references=references,
                    query_time_ms=query_time_ms
                )
            else:
                # Tier 2: Fallback to Gemini without specific context
                logger.info(f"No vector results found for query, using Gemini fallback for user {user_id}")

                gemini_start_time = perf_counter()
                gemini_response = self.gemini_client.generate_content(prompt=query)
                gemini_time = perf_counter() - gemini_start_time

                total_time = perf_counter() - start_time
                query_time_ms = int(total_time * 1000)

                # Log fallback response
                structured_logger.log_chat_interaction(
                    user_id=user_id or "anonymous",
                    query=query[:100] + "..." if len(query) > 100 else query,
                    response=gemini_response["text"][:200] + "..." if len(gemini_response["text"]) > 200 else gemini_response["text"],
                    confidence_score=gemini_response["confidence"],
                    execution_time=query_time_ms,
                    source_type="fallback",
                    chapter_id=chapter_id
                )

                return ChatResponse(
                    response=gemini_response["text"],
                    confidence_score=gemini_response["confidence"],
                    source_type="fallback",
                    references=[],
                    query_time_ms=query_time_ms
                )

        except Exception as e:
            total_time = perf_counter() - start_time
            query_time_ms = int(total_time * 1000)

            # Log error
            structured_logger.log_error(
                error_type="RAG_SERVICE_ERROR",
                error_message=str(e),
                endpoint="/chat",
                user_id=user_id
            )

            return ChatResponse(
                response="I encountered an error while processing your request. Please try again.",
                confidence_score=0.0,
                source_type="error",
                references=[],
                query_time_ms=query_time_ms
            )

    def get_search_results(self, query: str, threshold: float = 0.7, max_results: int = 5) -> List[SearchResult]:
        """
        Get search results from vector database
        """
        try:
            vector_results = self.embedding_service.search_similar_content(
                query=query,
                threshold=threshold,
                limit=max_results
            )

            search_results = []
            for result in vector_results:
                search_results.append(
                    SearchResult(
                        chapter_id=result["chapter_id"],
                        chapter_title=self._get_chapter_title(result["chapter_id"]),
                        content_snippet=result["content"][:200] + "..." if len(result["content"]) > 200 else result["content"],
                        similarity_score=result["similarity_score"]
                    )
                )

            return search_results

        except Exception as e:
            logger.error(f"Error in search: {str(e)}")
            return []

    def _get_chapter_title(self, chapter_id: str) -> str:
        """
        Get chapter title from database
        """
        db: Session = SessionLocal()
        try:
            chapter = db.query(Chapter).filter(Chapter.id == chapter_id).first()
            return chapter.title if chapter else f"Chapter {chapter_id}"
        except Exception:
            return f"Chapter {chapter_id}"
        finally:
            db.close()

    def _save_chat_history(self, user_id: str, query: str, response: str, confidence_score: float,
                          source_type: str, chapter_id: Optional[str] = None):
        """
        Save chat history to database
        """
        db: Session = SessionLocal()
        try:
            chat_history = ChatHistory(
                id=f"chat_{datetime.utcnow().timestamp()}_{user_id[:8]}",
                user_id=user_id,
                chapter_id=chapter_id,
                user_query=query,
                ai_response=response,
                confidence_score=confidence_score,
                source_type=source_type,
                timestamp=datetime.utcnow()
            )
            db.add(chat_history)
            db.commit()
        except Exception as e:
            logger.error(f"Error saving chat history: {str(e)}")
            db.rollback()
        finally:
            db.close()


# Global instance
rag_service = RAGService()