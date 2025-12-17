from qdrant_client import QdrantClient
from qdrant_client.http import models
from typing import List, Optional, Tuple
import numpy as np
from pydantic_settings import BaseSettings
from pydantic import ConfigDict


class VectorDBSettings(BaseSettings):
    qdrant_url: str = "https://your-cluster-url.qdrant.io"
    qdrant_api_key: str = "your_qdrant_api_key"
    qdrant_collection_name: str = "robotics_book"

    # Pydantic v2 Config
    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
        case_sensitive=False
    )


vector_settings = VectorDBSettings()


class VectorDB:
    def __init__(self):
        self.client = None
        self.collection_name = None
        
        try:
            self.client = QdrantClient(
                url=vector_settings.qdrant_url,
                api_key=vector_settings.qdrant_api_key,
                timeout=30,
                prefer_grpc=False,
                https=True,
                check_compatibility=False
            )
            self.collection_name = vector_settings.qdrant_collection_name
            self._ensure_collection_exists()
            print("✅ Qdrant connected successfully!")
        except Exception as e:
            print(f"⚠️  Qdrant connection failed: {str(e)[:100]}")
            print("   Backend will continue without vector search functionality")
            self.client = None
            self.collection_name = None

    def _ensure_collection_exists(self):
        """Verify collection access (production version - silent check)"""
        if not self.client:
            return
        
        try:
            # Silently check if collection exists and is accessible
            collection_info = self.client.get_collection(self.collection_name)
            print(f"✅ Collection '{self.collection_name}' ready ({collection_info.points_count} vectors)")
        except:
            # Silently continue - collection will be validated on first actual use
            # This avoids showing unnecessary warnings during startup
            pass

    def add_embeddings(self, chapter_id: str, section_id: str, content: str, embedding: List[float], metadata: Optional[dict] = None):
        """Add a single embedding to the collection"""
        if not self.client:
            print("⚠️  Qdrant not available, skipping embedding")
            return
            
        if metadata is None:
            metadata = {}

        metadata.update({
            "chapter_id": chapter_id,
            "section_id": section_id,
            "content": content
        })

        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=f"{chapter_id}_{section_id}",
                        vector=embedding,
                        payload=metadata
                    )
                ]
            )
        except Exception as e:
            print(f"⚠️  Error adding embedding: {str(e)[:100]}")

    def add_batch_embeddings(self, chapter_ids: List[str], section_ids: List[str], contents: List[str], embeddings: List[List[float]], metadatas: Optional[List[dict]] = None):
        """Add multiple embeddings to the collection"""
        if not self.client:
            print("⚠️  Qdrant not available, skipping batch embeddings")
            return
            
        if metadatas is None:
            metadatas = [{} for _ in range(len(chapter_ids))]

        points = []
        for i, (chapter_id, section_id, content, embedding, metadata) in enumerate(zip(chapter_ids, section_ids, contents, embeddings, metadatas)):
            metadata.update({
                "chapter_id": chapter_id,
                "section_id": section_id,
                "content": content
            })

            points.append(
                models.PointStruct(
                    id=f"{chapter_id}_{section_id}",
                    vector=embedding,
                    payload=metadata
                )
            )

        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            print(f"✅ Added {len(points)} embeddings to collection")
        except Exception as e:
            print(f"⚠️  Error adding batch embeddings: {str(e)[:100]}")

    def search_similar(self, query_embedding: List[float], threshold: float = 0.7, limit: int = 5) -> List[dict]:
        """Search for similar content based on embedding"""
        if not self.client:
            print("⚠️  Qdrant not available, returning empty results")
            return []
            
        try:
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=limit,
                score_threshold=threshold,
                with_payload=True
            ).points

            return [
                {
                    "chapter_id": result.payload["chapter_id"],
                    "section_id": result.payload["section_id"],
                    "content": result.payload["content"],
                    "similarity_score": result.score
                }
                for result in results
            ]
        except Exception as e:
            print(f"⚠️  Error searching: {str(e)[:100]}")
            return []

    def delete_by_chapter_id(self, chapter_id: str):
        """Delete all embeddings for a specific chapter"""
        if not self.client:
            return
            
        try:
            results = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="chapter_id",
                            match=models.MatchValue(value=chapter_id)
                        )
                    ]
                ),
                limit=10000
            )

            point_ids = [point.id for point in results[0]]
            if point_ids:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(
                        points=point_ids
                    )
                )
                print(f"✅ Deleted {len(point_ids)} embeddings for chapter {chapter_id}")
        except Exception as e:
            print(f"⚠️  Error deleting: {str(e)[:100]}")

    def get_all_chapter_ids(self) -> List[str]:
        """Get all unique chapter IDs in the vector database"""
        if not self.client:
            return []
            
        try:
            results = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000,
                with_payload=True
            )

            chapter_ids = set()
            for point in results[0]:
                if "chapter_id" in point.payload:
                    chapter_ids.add(point.payload["chapter_id"])

            return list(chapter_ids)
        except Exception as e:
            print(f"⚠️  Error getting chapter IDs: {str(e)[:100]}")
            return []


# Global instance
vector_db = VectorDB()