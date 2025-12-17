# gemini_client.py

import google.generativeai as genai
from typing import List, Optional, Dict, Any
from pydantic_settings import BaseSettings
from pydantic import ConfigDict
import logging

logger = logging.getLogger(__name__)


class GeminiSettings(BaseSettings):
    google_api_key: str = "your_gemini_api_key"

    # Pydantic v2 Config
    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
        case_sensitive=False
    )


gemini_settings = GeminiSettings()


class GeminiClient:
    def __init__(self):
        try:
            genai.configure(api_key=gemini_settings.google_api_key)
            
            # Main model with 1000 token limit
            self.model = genai.GenerativeModel(
                'models/gemini-2.5-flash',
                generation_config={
                    "temperature": 0.2,
                    "max_output_tokens": 1000,
                    "top_p": 0.8,
                    "top_k": 40
                }
            )
            
            # Chat model with same config
            self.chat_model = genai.GenerativeModel(
                'models/gemini-2.5-flash',
                generation_config={
                    "temperature": 0.2,
                    "max_output_tokens": 1000,
                    "top_p": 0.8,
                    "top_k": 40
                }
            )
            
            print("✅ Gemini AI (2.5-flash) ready!")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini: {str(e)}")
            print(f"⚠️  Gemini AI initialization failed")
            raise

    def generate_content(self, prompt: str, context: Optional[str] = None) -> Dict[str, Any]:
        """Generate content based on the prompt and optional context"""
        try:
            full_prompt = prompt
            if context:
                full_prompt = f"Context: {context}\n\nQuestion: {prompt}"

            response = self.model.generate_content(full_prompt)

            return {
                "text": response.text if response.text else "",
                "safety_ratings": [rating.to_dict() for rating in response.candidates[0].safety_ratings] if response.candidates else [],
                "confidence": self._calculate_confidence(response.text if response.text else "")
            }
        except Exception as e:
            logger.error(f"Error generating content: {str(e)}")
            return {
                "text": "I encountered an error while processing your request. Please try again.",
                "safety_ratings": [],
                "confidence": 0.0
            }

    def start_chat(self, context: Optional[str] = None):
        """Start a chat session with optional context"""
        return self.chat_model.start_chat(history=[])

    def chat_with_context(self, message: str, context: Optional[str] = None, chat_history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        """Chat with the model, providing context and maintaining conversation history"""
        try:
            chat = self.start_chat(context)

            if chat_history:
                for item in chat_history:
                    if item['role'] == 'user':
                        chat.send_message(item['content'])

            response = chat.send_message(message)

            return {
                "response": response.text if response.text else "",
                "confidence": self._calculate_confidence(response.text if response.text else ""),
                "safety_ratings": [rating.to_dict() for rating in response.candidates[0].safety_ratings] if response.candidates else []
            }
        except Exception as e:
            logger.error(f"Error in chat: {str(e)}")
            return {
                "response": "I encountered an error while processing your request. Please try again.",
                "confidence": 0.0,
                "safety_ratings": []
            }

    def embed_content(self, text: str) -> List[float]:
        """Generate embeddings for the given text"""
        try:
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            return []
    
    def _calculate_confidence(self, text: str) -> float:
        """Calculate confidence score based on response length and quality"""
        if not text:
            return 0.0
        
        word_count = len(text.split())
        if word_count < 5:
            return 0.3
        elif word_count < 20:
            return 0.6
        else:
            return 0.9


# Singleton instance
gemini_client = GeminiClient()