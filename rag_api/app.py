from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
import os
import json
import logging
import time
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager
import asyncio
from functools import lru_cache
import concurrent.futures

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger("rag_api")

# Configuration - Optimized for performance and reliability
class Config:
    QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
    OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "LogsCollection")
    
    # Optimized timeout settings
    EMBEDDING_TIMEOUT = int(os.getenv("EMBEDDING_TIMEOUT", "30"))
    LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "45"))  # Reduced from 60 to 45 seconds
    QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "30"))
    
    # Performance settings
    MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "2000"))  # Reduced
    DEFAULT_MAX_RESULTS = int(os.getenv("DEFAULT_MAX_RESULTS", "3"))   # Reduced
    
    # Retry settings
    MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
    RETRY_DELAY = float(os.getenv("RETRY_DELAY", "2.0"))
    
    # Ollama optimization - reduced parameters for faster generation
    OLLAMA_OPTIONS = {
        "temperature": 0.1,
        "top_p": 0.9,
        "num_predict": 300,  # Further reduced response length
        "num_ctx": 1024      # Reduced context window
    }

# Request/Response Models
class QueryRequest(BaseModel):
    query: str
    application: Optional[str] = None
    environment: Optional[str] = None
    service_id: Optional[str] = None
    log_type: Optional[str] = None
    max_results: int = Config.DEFAULT_MAX_RESULTS
    include_sources: bool = True
    score_threshold: Optional[float] = None

class SearchResult(BaseModel):
    text: str
    service_id: str
    log_type: str
    timestamp: Optional[int]
    score: float
    application: str
    environment: str

class QueryResponse(BaseModel):
    answer: str
    context_chunks: List[SearchResult]
    total_chunks_retrieved: int
    sources: List[Dict[str, Any]]
    processing_time: float
    search_metrics: Dict[str, Any]

class HealthResponse(BaseModel):
    status: str
    version: str
    dependencies: Dict[str, str]
    timestamp: str

# Initialize clients
def initialize_clients():
    """Initialize clients with connection testing"""
    clients = {}
    
    try:
        qdrant_client = QdrantClient(
            url=Config.QDRANT_URL,
            timeout=Config.QDRANT_TIMEOUT
        )
        
        # Test connection
        collections = qdrant_client.get_collections()
        logger.info(f"✅ Qdrant connected. Available collections: {[col.name for col in collections.collections]}")
        clients['qdrant'] = qdrant_client
        
    except Exception as e:
        logger.error(f"❌ Failed to connect to Qdrant: {e}")
        clients['qdrant'] = None
    
    # Create a thread pool for blocking operations
    clients['thread_pool'] = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    
    return clients

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan manager for startup and shutdown events"""
    # Startup
    logger.info("🚀 Starting RAG API Server")
    app.state.clients = initialize_clients()
    app.state.start_time = time.time()
    
    # Verify all dependencies
    await verify_dependencies()
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down RAG API Server")
    if app.state.clients.get('qdrant'):
        app.state.clients['qdrant'].close()
    if app.state.clients.get('thread_pool'):
        app.state.clients['thread_pool'].shutdown(wait=False)

# Initialize FastAPI app
app = FastAPI(
    title="ECS Log RAG API",
    version="2.2.0",
    description="Optimized RAG API for ECS log analysis with improved timeout handling",
    lifespan=lifespan
)

# Dependency Verification
async def verify_dependencies():
    """Verify all external dependencies are available"""
    dependencies_status = {}
    
    # Check Ollama with quick test
    try:
        # Test with a very short prompt and timeout
        test_response = requests.post(
            f"{Config.OLLAMA_URL}/api/generate",
            json={
                "model": Config.LLM_MODEL,
                "prompt": "Say 'OK'",
                "stream": False,
                "options": {"num_predict": 5}  # Very short response
            },
            timeout=10
        )
        
        if test_response.status_code == 200:
            dependencies_status['ollama'] = {
                'status': 'healthy',
                'model_loaded': True,
                'test_response': test_response.json().get('response', 'OK')
            }
            logger.info("✅ Ollama connection and model loading verified")
        else:
            dependencies_status['ollama'] = {
                'status': 'unhealthy', 
                'error': f"HTTP {test_response.status_code}: {test_response.text}"
            }
            logger.error(f"❌ Ollama test failed: {test_response.status_code}")
            
    except requests.exceptions.Timeout:
        dependencies_status['ollama'] = {'status': 'unhealthy', 'error': 'Test timeout - Ollama is slow'}
        logger.error("❌ Ollama test timeout - service is responding slowly")
    except Exception as e:
        dependencies_status['ollama'] = {'status': 'unhealthy', 'error': str(e)}
        logger.error(f"❌ Ollama connection failed: {e}")
    
    # Check Qdrant
    try:
        qdrant_client = app.state.clients.get('qdrant')
        if qdrant_client:
            collection_info = qdrant_client.get_collection(Config.QDRANT_COLLECTION)
            dependencies_status['qdrant'] = {
                'status': 'healthy',
                'vectors_count': collection_info.vectors_count,
                'points_count': collection_info.points_count
            }
            logger.info(f"✅ Qdrant collection verified: {collection_info.points_count} points")
        else:
            dependencies_status['qdrant'] = {'status': 'unhealthy', 'error': 'Client not initialized'}
    except Exception as e:
        dependencies_status['qdrant'] = {'status': 'unhealthy', 'error': str(e)}
        logger.error(f"❌ Qdrant connection failed: {e}")
    
    app.state.dependencies_status = dependencies_status

# Utility Functions
async def run_in_threadpool(func, *args, **kwargs):
    """Run blocking functions in threadpool"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        app.state.clients.get('thread_pool'), 
        lambda: func(*args, **kwargs)
    )

async def retry_with_backoff(func, *args, **kwargs):
    """Retry function with exponential backoff"""
    last_exception = None
    for attempt in range(Config.MAX_RETRIES):
        try:
            return await func(*args, **kwargs)
        except requests.exceptions.Timeout:
            last_exception = f"Timeout on attempt {attempt + 1}"
            if attempt < Config.MAX_RETRIES - 1:
                delay = Config.RETRY_DELAY * (2 ** attempt)
                logger.warning(f"Retry {attempt + 1}/{Config.MAX_RETRIES} after {delay}s: Timeout")
                await asyncio.sleep(delay)
        except Exception as e:
            last_exception = e
            if attempt < Config.MAX_RETRIES - 1:
                delay = Config.RETRY_DELAY * (2 ** attempt)
                logger.warning(f"Retry {attempt + 1}/{Config.MAX_RETRIES} after {delay}s: {e}")
                await asyncio.sleep(delay)
    
    raise Exception(f"All retries failed: {last_exception}")

@lru_cache(maxsize=500)
async def generate_embedding_cached(text: str) -> List[float]:
    """Generate embedding with caching for frequent queries"""
    return await generate_embedding(text)

async def generate_embedding(text: str) -> List[float]:
    """Generate embedding for query using Ollama"""
    def _generate():
        response = requests.post(
            f"{Config.OLLAMA_URL}/api/embeddings",
            json={"model": Config.EMBEDDING_MODEL, "prompt": text},
            timeout=Config.EMBEDDING_TIMEOUT
        )
        response.raise_for_status()
        data = response.json()
        
        if "embedding" not in data:
            raise ValueError("No embedding in response")
        
        return data["embedding"]
    
    return await run_in_threadpool(_generate)

def build_search_filters(request: QueryRequest) -> Optional[Filter]:
    """Build Qdrant filters based on query metadata"""
    must_conditions = []
    
    filter_mappings = {
        "application": request.application,
        "environment": request.environment,
        "service_id": request.service_id,
        "log_type": request.log_type
    }
    
    for field, value in filter_mappings.items():
        if value:
            must_conditions.append(
                FieldCondition(key=field, match=MatchValue(value=value))
            )
    
    return Filter(must=must_conditions) if must_conditions else None

def format_search_results(search_results, score_threshold: Optional[float] = None):
    """Format search results into structured context"""
    context_chunks = []
    sources = []
    
    for hit in search_results:
        if score_threshold and hit.score < score_threshold:
            continue
            
        payload = hit.payload
        
        result = SearchResult(
            text=payload['chunk'],
            service_id=payload['service_id'],
            log_type=payload.get('log_type', 'INFO'),
            timestamp=payload.get('timestamp'),
            score=hit.score,
            application=payload.get('application', 'unknown'),
            environment=payload.get('environment', 'unknown')
        )
        
        context_chunks.append(result)
        sources.append({
            "service_id": payload["service_id"],
            "log_type": payload.get("log_type", "INFO"),
            "timestamp": payload.get("timestamp"),
            "score": hit.score,
            "application": payload.get("application"),
            "environment": payload.get("environment")
        })
    
    return context_chunks, sources

async def generate_llm_response_fast(query: str, context_chunks: List[SearchResult]) -> str:
    """Generate LLM response with optimized prompt and aggressive timeout"""
    # Format context efficiently - limit context size aggressively
    context_parts = []
    total_length = 0
    max_context_length = Config.MAX_CONTEXT_LENGTH
    
    for chunk in context_chunks:
        # Very compact format
        chunk_text = f"[{chunk.service_id}:{chunk.log_type}] {chunk.text}\n"
        if total_length + len(chunk_text) > max_context_length:
            break
        context_parts.append(chunk_text)
        total_length += len(chunk_text)
    
    context = "".join(context_parts)
    
    # Ultra-compact prompt for fastest generation
    prompt = f"""Logs: {context}
Question: {query}
Brief analysis:"""
    
    def _generate():
        response = requests.post(
            f"{Config.OLLAMA_URL}/api/generate",
            json={
                "model": Config.LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": Config.OLLAMA_OPTIONS
            },
            timeout=Config.LLM_TIMEOUT  # Aggressive timeout
        )
        response.raise_for_status()
        return response.json()["response"]
    
    return await run_in_threadpool(_generate)

async def generate_llm_response_with_fallback(query: str, context_chunks: List[SearchResult]) -> str:
    """Generate LLM response with timeout fallback"""
    try:
        # Try the fast version first
        return await asyncio.wait_for(
            generate_llm_response_fast(query, context_chunks),
            timeout=Config.LLM_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning("⚠️ LLM generation timeout - using fallback response")
        # Create a simple summary without LLM
        services = list(set(chunk.service_id for chunk in context_chunks))
        log_types = list(set(chunk.log_type for chunk in context_chunks))
        
        return f"Found {len(context_chunks)} relevant log entries from services: {', '.join(services)}. Log types: {', '.join(log_types)}. The system is currently experiencing high load - please try again later for detailed analysis."

# API Endpoints
@app.get("/", response_model=HealthResponse)
async def health_check():
    """Comprehensive health check endpoint"""
    from datetime import datetime
    return HealthResponse(
        status="healthy",
        version="2.2.0",
        dependencies=app.state.dependencies_status,
        timestamp=datetime.utcnow().isoformat()
    )

@app.get("/health/detailed")
async def detailed_health():
    """Detailed health check with performance info"""
    return {
        "status": "healthy",
        "version": "2.2.0",
        "uptime": time.time() - app.state.start_time,
        "dependencies": app.state.dependencies_status,
        "config": {
            "llm_timeout": Config.LLM_TIMEOUT,
            "max_context_length": Config.MAX_CONTEXT_LENGTH,
            "max_results": Config.DEFAULT_MAX_RESULTS
        }
    }

@app.post("/api/rag/search", response_model=QueryResponse)
async def search_ecs_logs(request: QueryRequest):
    """
    Optimized RAG endpoint with aggressive timeout handling
    """
    start_time = time.time()
    search_metrics = {}
    
    try:
        logger.info(f"🔍 RAG search started: '{request.query}'")
        
        # 1. Generate embedding for the query
        embedding_start = time.time()
        query_embedding = await generate_embedding_cached(request.query)
        search_metrics["embedding_time"] = time.time() - embedding_start
        logger.info(f"✅ Embedding generated ({len(query_embedding)} dim) in {search_metrics['embedding_time']:.2f}s")
        
        # 2. Build filters and search Qdrant
        search_start = time.time()
        search_filters = build_search_filters(request)
        
        qdrant_client = app.state.clients.get('qdrant')
        if not qdrant_client:
            raise HTTPException(status_code=503, detail="Qdrant client not available")
        
        search_results = qdrant_client.search(
            collection_name=Config.QDRANT_COLLECTION,
            query_vector=query_embedding,
            query_filter=search_filters,
            limit=request.max_results,
            score_threshold=request.score_threshold
        )
        
        search_metrics["search_time"] = time.time() - search_start
        search_metrics["results_found"] = len(search_results)
        logger.info(f"✅ Qdrant search found {len(search_results)} results in {search_metrics['search_time']:.2f}s")
        
        if not search_results:
            return QueryResponse(
                answer="No relevant log entries found for your query.",
                context_chunks=[],
                total_chunks_retrieved=0,
                sources=[],
                processing_time=time.time() - start_time,
                search_metrics=search_metrics
            )
        
        # 3. Format context
        context_chunks, sources = format_search_results(search_results, request.score_threshold)
        
        # 4. Generate LLM response with aggressive timeout handling
        llm_start = time.time()
        try:
            answer = await generate_llm_response_with_fallback(request.query, context_chunks)
            search_metrics["llm_time"] = time.time() - llm_start
            search_metrics["answer_length"] = len(answer)
            search_metrics["llm_status"] = "success"
            
        except Exception as e:
            search_metrics["llm_time"] = time.time() - llm_start
            search_metrics["llm_status"] = "error"
            search_metrics["llm_error"] = str(e)
            
            # Fallback: create basic response without LLM
            services = list(set(chunk.service_id for chunk in context_chunks))
            answer = f"Found {len(context_chunks)} log entries from {', '.join(services)}. LLM service unavailable: {str(e)}"
            logger.warning(f"⚠️ LLM failed, using fallback: {e}")
        
        total_time = time.time() - start_time
        search_metrics["total_time"] = total_time
        
        logger.info(f"✅ RAG search completed in {total_time:.2f}s (LLM: {search_metrics.get('llm_status', 'unknown')})")
        
        response = QueryResponse(
            answer=answer,
            context_chunks=context_chunks if request.include_sources else [],
            total_chunks_retrieved=len(search_results),
            sources=sources if request.include_sources else [],
            processing_time=total_time,
            search_metrics=search_metrics
        )
        
        return response
        
    except Exception as e:
        error_time = time.time() - start_time
        logger.error(f"❌ RAG search failed after {error_time:.2f}s: {str(e)}")
        raise HTTPException(status_code=500, detail=f"RAG search failed: {str(e)}")

@app.get("/debug/ollama-test")
async def debug_ollama_test():
    """Test Ollama with various prompt lengths"""
    test_cases = [
        {"prompt": "Say OK", "max_tokens": 5},
        {"prompt": "What is 2+2? Answer in one word.", "max_tokens": 10},
        {"prompt": "List three colors:", "max_tokens": 15}
    ]
    
    results = []
    for test in test_cases:
        try:
            start_time = time.time()
            response = requests.post(
                f"{Config.OLLAMA_URL}/api/generate",
                json={
                    "model": Config.LLM_MODEL,
                    "prompt": test["prompt"],
                    "stream": False,
                    "options": {"num_predict": test["max_tokens"]}
                },
                timeout=15
            )
            duration = time.time() - start_time
            
            if response.status_code == 200:
                results.append({
                    "test": test["prompt"],
                    "status": "success",
                    "duration": f"{duration:.2f}s",
                    "response": response.json().get("response", "No response"),
                    "tokens_used": response.json().get("eval_count", 0)
                })
            else:
                results.append({
                    "test": test["prompt"],
                    "status": f"error_{response.status_code}",
                    "duration": f"{duration:.2f}s",
                    "error": response.text
                })
                
        except requests.exceptions.Timeout:
            results.append({
                "test": test["prompt"],
                "status": "timeout",
                "duration": ">15s",
                "error": "Request timed out"
            })
        except Exception as e:
            results.append({
                "test": test["prompt"],
                "status": "error",
                "duration": "N/A",
                "error": str(e)
            })
    
    return {"ollama_performance": results}

@app.get("/config")
async def get_config():
    """Get current configuration"""
    return {
        "ollama_url": Config.OLLAMA_URL,
        "llm_model": Config.LLM_MODEL,
        "embedding_model": Config.EMBEDDING_MODEL,
        "qdrant_url": Config.QDRANT_URL,
        "qdrant_collection": Config.QDRANT_COLLECTION,
        "timeouts": {
            "llm": Config.LLM_TIMEOUT,
            "embedding": Config.EMBEDDING_TIMEOUT,
            "qdrant": Config.QDRANT_TIMEOUT
        },
        "limits": {
            "max_context_length": Config.MAX_CONTEXT_LENGTH,
            "default_max_results": Config.DEFAULT_MAX_RESULTS,
            "max_retries": Config.MAX_RETRIES
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_config=None
    )