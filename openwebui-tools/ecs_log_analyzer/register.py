"""
title: ECS Log Analyzer
author: Gajraj Parihar
description: Query ECS logs from our Qdrant database via the RAG API.
version: 0.1.0
"""

from typing import Any, Callable
import requests
from pydantic import BaseModel, Field

class EventEmitter:
    """Helper class to send status updates back to the Open WebUI interface."""
    def __init__(self, event_emitter: Callable[[dict], Any] = None):
        self.event_emitter = event_emitter

    async def emit(self, description: str, status: str = "in_progress", done: bool = False):
        if self.event_emitter:
            await self.event_emitter({
                "type": "status",
                "data": {
                    "status": status,
                    "description": description,
                    "done": done,
                },
            })

    async def progress_update(self, description: str):
        await self.emit(description)

    async def success_update(self, description: str):
        await self.emit(description, "success", True)

    async def error_update(self, description: str):
        await self.emit(description, "error", True)


class Tools:
    class Valves(BaseModel):
        rag_api_base_url: str = Field(
            default="http://rag_api:8000",
            description="Base URL for the RAG API service"
        )
        timeout: int = Field(
            default=60,
            description="Request timeout in seconds"
        )

    def __init__(self):
        self.valves = self.Valves()

    async def search_ecs_logs(
        self,
        query: str,
        __event_emitter__: Callable[[dict], Any]
    ) -> str:

        event_emitter = EventEmitter(__event_emitter__)

        try:
            await event_emitter.progress_update("Connecting to ECS Log API...")

            api_url = f"{self.valves.rag_api_base_url}/api/rag/search"
            payload = {
                "query": query, 
                "max_results": 5,
                "score_threshold": 0.7  # Optional: add score threshold
            }

            headers = {
                "Content-Type": "application/json",
                "User-Agent": "OpenWebUI-ECS-Log-Analyzer/0.1.0"
            }

            response = requests.post(
                api_url, 
                json=payload, 
                timeout=self.valves.timeout,
                headers=headers
            )
            response.raise_for_status()

            await event_emitter.progress_update("Analyzing log data...")

            data = response.json()

            # Enhanced response formatting
            result = self.format_response(data)
            
            await event_emitter.success_update("Found relevant log entries!")

            return result

        except requests.exceptions.ConnectionError:
            msg = "Error: Could not connect to the RAG API. Please check if the service is running and the URL is correct."
            await event_emitter.error_update(msg)
            return msg

        except requests.exceptions.Timeout:
            msg = f"Error: The request to the RAG API timed out after {self.valves.timeout} seconds."
            await event_emitter.error_update(msg)
            return msg

        except requests.exceptions.HTTPError as e:
            msg = f"HTTP Error {response.status_code}: {str(e)}"
            await event_emitter.error_update(msg)
            return msg

        except Exception as e:
            msg = f"Unexpected error: {str(e)}"
            await event_emitter.error_update(msg)
            return msg

    def format_response(self, data: dict) -> str:
        """Format the API response for better readability"""
        answer = data.get('answer', 'No answer provided')
        total_chunks = data.get('total_chunks_retrieved', 0)
        
        response_text = f"**ECS Log Analysis Results**\n\n"
        response_text += f"**Answer:** {answer}\n\n"
        response_text += f"**Sources:** {total_chunks} log chunks retrieved.\n"
        
        # Include sources if available
        if 'sources' in data and data['sources']:
            response_text += "\n**Relevant Log Entries:**\n"
            for i, source in enumerate(data['sources'][:5], 1):
                response_text += f"{i}. "
                if 'metadata' in source:
                    if 'container_name' in source['metadata']:
                        response_text += f"Container: {source['metadata']['container_name']} | "
                    if 'timestamp' in source['metadata']:
                        response_text += f"Time: {source['metadata']['timestamp']} | "
                response_text += f"Score: {source.get('score', 'N/A')}\n"
                response_text += f"   Content: {source.get('content', '')[:200]}...\n\n"
        
        return response_text


# Expose to WebUI
tool = {
    "search_ecs_logs": Tools().search_ecs_logs
}