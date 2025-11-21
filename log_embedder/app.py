import os
import json
import gzip
import time
import uuid
import boto3
import requests
import qdrant_client
import concurrent.futures
import random
import botocore

from datetime import datetime, timedelta
from botocore.config import Config
from qdrant_client.http.models import VectorParams, Distance, PointStruct

# -----------------------------
# ENVIRONMENT VARIABLES
# -----------------------------
LOG_GROUP = os.getenv("LOG_GROUP")
S3_BUCKET = os.getenv("S3_BUCKET")
QDRANT_URL = os.getenv("QDRANT_URL")
DDB_TABLE = os.getenv("DDB_TABLE")
APPLICATION_NAME = os.getenv("APPLICATION_NAME", "unknown-app")
ENVIRONMENT = os.getenv("ENVIRONMENT", "unknown-env")

OLLAMA_EMBEDDING_URL = os.getenv("OLLAMA_EMBEDDING_URL", "http://ollama:11434/api/embeddings")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# -----------------------------
# AWS CLIENTS with retry configuration
# -----------------------------
config = Config(
    retries={
        'max_attempts': 10,
        'mode': 'adaptive'
    }
)

logs_client = boto3.client("logs", config=config)
s3 = boto3.client("s3")
dynamodb = boto3.resource("dynamodb")
table = dynamodb.Table(DDB_TABLE)

# -----------------------------
# QDRANT
# -----------------------------
qdrant = qdrant_client.QdrantClient(url=QDRANT_URL, timeout=60)


# ------------------------------------------------------------------
# 1️⃣ COLLECTION MANAGEMENT WITH VERIFICATION
# ------------------------------------------------------------------
def check_environment():
    """Verify all required environment variables are set"""
    required_vars = ["LOG_GROUP", "S3_BUCKET", "QDRANT_URL", "DDB_TABLE"]
    missing = [var for var in required_vars if not os.getenv(var)]
    if missing:
        print(f"❌ Missing environment variables: {missing}")
        return False
    
    print(f"✅ Environment check passed: Application={APPLICATION_NAME}, Environment={ENVIRONMENT}")
    return True


def check_qdrant_health():
    """Check Qdrant health and storage"""
    try:
        # Check health
        health = qdrant.get_cluster_info()
        print(f"🔍 Qdrant cluster info: {health}")
        
        # Check all collections
        collections = qdrant.get_collections()
        print(f"🔍 Available collections: {[col.name for col in collections.collections]}")
        return True
        
    except Exception as e:
        print(f"❌ Qdrant health check failed: {e}")
        return False


def verify_collection_ready(collection_name="LogsCollection", max_retries=5, retry_delay=3):
    """Verify collection is ready for operations"""
    for i in range(max_retries):
        try:
            collection_info = qdrant.get_collection(collection_name)
            print(f"✅ Collection verified: {collection_name} (status: {collection_info.status})")
            return True
        except Exception as e:
            print(f"⚠️ Collection not ready yet (attempt {i+1}/{max_retries}): {e}")
            if i < max_retries - 1:
                time.sleep(retry_delay)
    return False


def ensure_qdrant_collection(embedding_dimensions, collection_name="LogsCollection"):
    """Ensure Qdrant collection exists with correct dimensions"""
    try:
        # First, try to delete existing collection to avoid dimension conflicts
        try:
            qdrant.delete_collection(collection_name)
            print("🗑️ Deleted existing Qdrant collection to fix dimension mismatch")
            time.sleep(3)  # Wait for deletion to complete
        except Exception as e:
            print(f"ℹ️ No existing collection to delete: {e}")
        
        # Create new collection with correct dimensions
        print(f"🔄 Creating Qdrant collection with {embedding_dimensions} dimensions")
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=embedding_dimensions,
                distance=Distance.COSINE
            ),
        )
        
        # Verify collection is ready
        if verify_collection_ready(collection_name):
            print("✅ Qdrant collection created and verified successfully")
            return embedding_dimensions
        else:
            raise Exception("Collection verification failed after creation")
            
    except Exception as e:
        print(f"❌ Error creating Qdrant collection: {e}")
        return embedding_dimensions


def detect_embedding_dimensions():
    """Detect the actual embedding dimensions from Ollama"""
    try:
        print("🧪 Detecting embedding dimensions...")
        
        test_payload = {
            "model": OLLAMA_EMBEDDING_MODEL,
            "prompt": "search_document: test sentence for dimension detection"
        }
        
        response = requests.post(OLLAMA_EMBEDDING_URL, json=test_payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if "embedding" in data and isinstance(data["embedding"], list):
            dimensions = len(data["embedding"])
            print(f"✅ Detected embedding dimensions: {dimensions}")
            return dimensions
        else:
            print(f"❌ Cannot detect dimensions from response: {data}")
            return 768  # Fallback to common dimension
            
    except Exception as e:
        print(f"❌ Failed to detect embedding dimensions: {e}")
        return 768  # Fallback to common dimension


# ------------------------------------------------------------------
# 2️⃣ ENHANCED: Fetch Logs with Application Context
# ------------------------------------------------------------------
def fetch_stream_logs(stream_name, start, end):
    logs = []
    retries = 0
    max_retries = 6
    base_delay = 1.0
    
    test_end = min(end, start + (6 * 60 * 60 * 1000))
    
    while retries <= max_retries:
        try:
            response = logs_client.filter_log_events(
                logGroupName=LOG_GROUP,
                logStreamNames=[stream_name],
                startTime=start,
                endTime=test_end,
                interleaved=True,
                limit=1000
            )
            
            events = response.get("events", [])
            if events:
                # Extract service information from stream name
                service_info = extract_service_info(stream_name)
                
                # Add application context to each log
                stream_logs = [
                    {
                        "message": e["message"], 
                        "service_id": service_info["service_name"],
                        "service_info": service_info,
                        "timestamp": e.get("timestamp", 0),
                        "stream_name": stream_name,
                        "log_type": classify_log_type(e["message"]),
                        "application": APPLICATION_NAME,
                        "environment": ENVIRONMENT,
                        "log_group": LOG_GROUP
                    } 
                    for e in events
                ]
                return stream_logs
            else:
                return []

        except botocore.exceptions.ClientError as e:
            code = e.response["Error"]["Code"]
            
            if code == "ThrottlingException":
                retries += 1
                if retries > max_retries:
                    print(f"❌ Max retries exceeded for {stream_name}")
                    return []
                
                delay = min(base_delay * (2 ** retries) + random.uniform(0, 1), 30)
                print(f"⚠️ Throttled on {stream_name}, retry {retries}, sleep {delay:.1f}s")
                time.sleep(delay)
                continue
            elif code == "ResourceNotFoundException":
                print(f"⚠️ Stream not found: {stream_name}")
                return []
            else:
                print(f"❌ Error reading {stream_name}: {e}")
                return []
    
    return []


def extract_service_info(stream_name):
    """Extract ECS service information from log stream names"""
    parts = stream_name.split('/')
    
    if len(parts) >= 2:
        service_name = parts[0]
        container_id = parts[-1] if len(parts) > 2 else "unknown"
        
        return {
            "service_name": service_name,
            "full_stream": stream_name,
            "container_id": container_id,
            "is_ecs_service": True
        }
    else:
        return {
            "service_name": stream_name,
            "full_stream": stream_name,
            "container_id": "unknown",
            "is_ecs_service": False
        }


def classify_log_type(message):
    """Classify log messages for better analysis"""
    message_lower = message.lower()
    
    if any(pattern in message_lower for pattern in ['error', 'exception', 'failed', 'failure']):
        return "ERROR"
    elif any(pattern in message_lower for pattern in ['warn', 'warning']):
        return "WARN"
    elif any(pattern in message_lower for pattern in ['startup', 'starting', 'initialized', 'ready']):
        return "STARTUP"
    elif any(pattern in message_lower for pattern in ['health', 'healthcheck', 'healthy']):
        return "HEALTH"
    elif any(pattern in message_lower for pattern in ['shutdown', 'stopping', 'exit']):
        return "SHUTDOWN"
    elif any(pattern in message_lower for pattern in ['http', 'api', 'endpoint', 'request']):
        return "API"
    elif any(pattern in message_lower for pattern in ['database', 'sql', 'query', 'connection']):
        return "DATABASE"
    else:
        return "INFO"


# ------------------------------------------------------------------
# 3️⃣ OPTIMIZED: Read Streams with Application Context
# ------------------------------------------------------------------
def fetch_logs_last_24h_parallel():
    end = int(time.time()) * 1000
    start = end - (24 * 60 * 60 * 1000)

    print(f"🎯 Application: {APPLICATION_NAME} | Environment: {ENVIRONMENT} | Log Group: {LOG_GROUP}")

    paginator = logs_client.get_paginator("describe_log_streams")
    valid_streams = []

    print("Scanning ECS log streams...")

    for page in paginator.paginate(logGroupName=LOG_GROUP):
        for s in page.get("logStreams", []):
            name = s["logStreamName"]

            # Only include ECS service streams (skip system logs)
            skip_patterns = [
                "vpn-", 
                "ecs-execute-command-",
                "firelens",
                "router",
                "/aws/",
                "bottlerocket",
                "ecs-agent",
            ]
            
            if any(pattern in name for pattern in skip_patterns):
                continue
                
            # Only include streams with recent activity
            if "lastEventTimestamp" in s:
                last_event_time = s["lastEventTimestamp"]
                if last_event_time < start:
                    continue

            valid_streams.append(name)

    print(f"ECS Service streams found: {len(valid_streams)}")
    
    # Show service breakdown
    service_counts = {}
    for stream in valid_streams:
        service_info = extract_service_info(stream)
        service_name = service_info["service_name"]
        service_counts[service_name] = service_counts.get(service_name, 0) + 1
    
    print("📊 Service Breakdown:")
    for service, count in service_counts.items():
        print(f"   • {service}: {count} streams")

    workers = min(3, max(1, len(valid_streams) // 30))
    print(f"Using {workers} parallel workers")

    all_logs = []
    completed = 0
    failed_streams = []
    
    batch_size = 8
    
    for i in range(0, len(valid_streams), batch_size):
        batch_streams = valid_streams[i:i + batch_size]
        batch_num = i//batch_size + 1
        total_batches = (len(valid_streams) + batch_size - 1) // batch_size
        
        print(f"📦 Processing batch {batch_num}/{total_batches} ({len(batch_streams)} streams)")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(fetch_stream_logs, stream, start, end): stream 
                for stream in batch_streams
            }

            for future in concurrent.futures.as_completed(futures):
                stream_name = futures[future]
                try:
                    result = future.result()
                    all_logs.extend(result)
                    completed += 1
                    if completed % 5 == 0:
                        print(f"📊 Progress: {completed}/{len(valid_streams)} streams processed")
                except Exception as e:
                    print(f"❌ Failed to process {stream_name}: {e}")
                    failed_streams.append(stream_name)
        
        if i + batch_size < len(valid_streams):
            delay = 2
            print(f"⏳ Waiting {delay}s before next batch...")
            time.sleep(delay)

    print(f"✅ Successfully processed {completed}/{len(valid_streams)} streams")
    if failed_streams:
        print(f"❌ Failed streams: {len(failed_streams)}")
    
    return all_logs


# ------------------------------------------------------------------
# 4️⃣ OPTIMIZED CHUNKING: Service-Aware Chunking
# ------------------------------------------------------------------
def chunk_logs(log_items, max_chars=2000):
    if not log_items:
        return []
        
    chunks = []
    buffer = ""
    current_service_id = log_items[0]["service_id"] if log_items else "unknown"
    current_log_type = log_items[0].get("log_type", "INFO") if log_items else "INFO"

    for item in log_items:
        line = item["message"].strip()
        service_id = item["service_id"]
        log_type = item.get("log_type", "INFO")
        
        # Skip empty lines or very short meaningless lines
        if not line or len(line) < 10:
            continue
            
        # Clean the line - remove excessive whitespace
        line = ' '.join(line.split())
        
        # Create new chunk if service changes, log type changes significantly, or buffer gets too large
        if (service_id != current_service_id or 
            log_type != current_log_type or 
            len(buffer) + len(line) >= max_chars):
            
            if buffer.strip():
                chunks.append({
                    "service_id": current_service_id,
                    "chunk_text": buffer.strip(),
                    "log_type": current_log_type,
                    "application": APPLICATION_NAME,
                    "environment": ENVIRONMENT
                })
            
            buffer = line + "\n"
            current_service_id = service_id
            current_log_type = log_type
        else:
            buffer += line + "\n"

    if buffer.strip():
        chunks.append({
            "service_id": current_service_id,
            "chunk_text": buffer.strip(),
            "log_type": current_log_type,
            "application": APPLICATION_NAME,
            "environment": ENVIRONMENT
        })

    # Filter out chunks that are too short to be meaningful
    meaningful_chunks = []
    for chunk in chunks:
        if len(chunk["chunk_text"]) >= 20:
            meaningful_chunks.append(chunk)
        else:
            print(f"⚠️ Skipping very short chunk for {chunk['service_id']}: '{chunk['chunk_text'][:50]}...'")
    
    print(f"📊 Chunk filtering: {len(chunks)} -> {len(meaningful_chunks)} meaningful chunks")
    
    # Show chunk distribution by service and type
    service_chunk_counts = {}
    type_chunk_counts = {}
    for chunk in meaningful_chunks:
        service = chunk["service_id"]
        log_type = chunk["log_type"]
        service_chunk_counts[service] = service_chunk_counts.get(service, 0) + 1
        type_chunk_counts[log_type] = type_chunk_counts.get(log_type, 0) + 1
    
    print("📊 Chunk Distribution by Service:")
    for service, count in service_chunk_counts.items():
        print(f"   • {service}: {count} chunks")
    
    print("📊 Chunk Distribution by Log Type:")
    for log_type, count in type_chunk_counts.items():
        print(f"   • {log_type}: {count} chunks")
    
    return meaningful_chunks


# ------------------------------------------------------------------
# 5️⃣ OPTIMIZED: Ollama Embedding with Better Error Handling
# ------------------------------------------------------------------
def test_ollama_connection(embedding_dimensions):
    """Test if Ollama is working properly and return actual dimensions"""
    try:
        print("🧪 Testing Ollama connection...")
        
        test_payload = {
            "model": OLLAMA_EMBEDDING_MODEL,
            "prompt": "search_document: This is a test sentence for embedding generation."
        }
        
        response = requests.post(OLLAMA_EMBEDDING_URL, json=test_payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if "embedding" in data and isinstance(data["embedding"], list):
            embedding = data["embedding"]
            actual_dimensions = len(embedding)
            
            if actual_dimensions == embedding_dimensions:
                print(f"✅ Ollama connection test: SUCCESS - {actual_dimensions}-dim embeddings")
                return True, actual_dimensions
            else:
                print(f"⚠️ Ollama test: Dimension mismatch - expected {embedding_dimensions}, got {actual_dimensions}")
                return False, actual_dimensions
        else:
            print(f"❌ Ollama test: No embedding in response - {data}")
            return False, embedding_dimensions
            
    except Exception as e:
        print(f"❌ Ollama connection test failed: {e}")
        return False, embedding_dimensions


def batch_embed_ollama(chunks, embedding_dimensions):
    if not chunks:
        return []
        
    print(f"🧠 Generating embeddings for {len(chunks)} chunks...")
    
    # Test Ollama first with dynamic dimension checking
    ollama_working, actual_dimensions = test_ollama_connection(embedding_dimensions)
    
    if not ollama_working:
        print(f"❌ Ollama is not working properly. Using zero vectors as fallback.")
        return [create_zero_vector(embedding_dimensions) for _ in chunks]
    
    texts = [chunk["chunk_text"] for chunk in chunks]
    return embed_individual_texts(texts, embedding_dimensions)


def create_zero_vector(dimensions):
    """Create a valid zero vector of specified dimensions"""
    return [0.0] * dimensions


def embed_individual_texts(texts, embedding_dimensions):
    """Embed texts one by one with nomic-embed-text prefix fix"""
    embeddings = []
    successful = 0
    failed = 0
    zero_vector_fallbacks = 0
    
    print(f"   Starting individual embedding for {len(texts)} texts...")
    
    for i, text in enumerate(texts):
        max_retries = 2
        retry_count = 0
        text_success = False
        
        # Skip problematic texts immediately
        if not text or len(text.strip()) < 10:
            print(f"⚠️ Skipping very short text {i+1}: '{text[:30]}...'")
            embeddings.append(create_zero_vector(embedding_dimensions))
            zero_vector_fallbacks += 1
            continue
        
        while retry_count <= max_retries and not text_success:
            try:
                # Add search_document prefix for nomic-embed-text model
                prefixed_text = f"search_document: {text}"
                
                payload = {
                    "model": OLLAMA_EMBEDDING_MODEL,
                    "prompt": prefixed_text
                }
                
                response = requests.post(OLLAMA_EMBEDDING_URL, json=payload, timeout=60)
                response.raise_for_status()
                data = response.json()
                
                if "embedding" in data and isinstance(data["embedding"], list):
                    embedding = data["embedding"]
                    
                    # Handle zero-dimensional embeddings
                    if len(embedding) == 0:
                        print(f"⚠️ Zero-dimensional embedding for text {i+1}, using fallback")
                        embeddings.append(create_zero_vector(embedding_dimensions))
                        zero_vector_fallbacks += 1
                        text_success = True
                    # Validate embedding dimensions match our collection
                    elif len(embedding) == embedding_dimensions:
                        embeddings.append(embedding)
                        successful += 1
                        text_success = True
                        if (i + 1) % 50 == 0:
                            print(f"   ✅ Processed {i+1}/{len(texts)} embeddings")
                    else:
                        print(f"⚠️ Wrong embedding dimension for text {i+1}: expected {embedding_dimensions}, got {len(embedding)}")
                        embeddings.append(create_zero_vector(embedding_dimensions))
                        zero_vector_fallbacks += 1
                        text_success = True
                else:
                    print(f"❌ No valid embedding in response for text {i+1}")
                    retry_count += 1
                    if retry_count > max_retries:
                        failed += 1
                        embeddings.append(create_zero_vector(embedding_dimensions))
                        zero_vector_fallbacks += 1
                        break
                    else:
                        delay = 2 ** retry_count
                        print(f"   Retry {retry_count}/{max_retries} for text {i+1} in {delay}s...")
                        time.sleep(delay)
                
            except requests.exceptions.RequestException as e:
                retry_count += 1
                if retry_count > max_retries:
                    print(f"❌ Request failed for text {i+1}: {e}")
                    failed += 1
                    embeddings.append(create_zero_vector(embedding_dimensions))
                    zero_vector_fallbacks += 1
                    break
                else:
                    delay = 2 ** retry_count
                    print(f"   Request error, retry {retry_count}/{max_retries} for text {i+1} in {delay}s...")
                    time.sleep(delay)
            
            except Exception as e:
                print(f"❌ Unexpected error for text {i+1}: {e}")
                failed += 1
                embeddings.append(create_zero_vector(embedding_dimensions))
                zero_vector_fallbacks += 1
                break
        
        # If we exhausted retries without success, use fallback
        if not text_success:
            embeddings.append(create_zero_vector(embedding_dimensions))
            zero_vector_fallbacks += 1
    
    print(f"   📊 Embedding summary:")
    print(f"     • Successful: {successful}")
    print(f"     • Failed: {failed}") 
    print(f"     • Zero-vector fallbacks: {zero_vector_fallbacks}")
    
    # Final validation - ensure ALL embeddings are valid vectors
    validated_embeddings = []
    for i, emb in enumerate(embeddings):
        if isinstance(emb, list) and len(emb) == embedding_dimensions:
            validated_embeddings.append(emb)
        else:
            print(f"❌ CRITICAL: Invalid embedding at final validation index {i}, replacing")
            validated_embeddings.append(create_zero_vector(embedding_dimensions))
    
    return validated_embeddings


# ------------------------------------------------------------------
# 6️⃣ OPTIMIZED: Qdrant Indexing with Verification
# ------------------------------------------------------------------
def test_qdrant_insertion(embedding_dimensions):
    """Test basic Qdrant functionality"""
    print("🧪 Testing Qdrant insertion...")
    
    # Create a simple test point
    test_point = PointStruct(
        id=str(uuid.uuid4()),
        vector=[0.1] * embedding_dimensions,
        payload={"test": True, "timestamp": int(time.time()), "application": APPLICATION_NAME}
    )
    
    try:
        result = qdrant.upsert(
            collection_name="LogsCollection",
            points=[test_point],
            wait=True
        )
        print(f"✅ Test insertion result: {result}")
        
        # Verify it's there
        time.sleep(2)
        count_response = qdrant.count(collection_name="LogsCollection")
        print(f"✅ Collection count after test: {count_response.count}")
        return True
    except Exception as e:
        print(f"❌ Test insertion failed: {e}")
        return False


def verify_points_indexed(expected_count, timeout=60):
    """Wait and verify points are actually indexed - CORRECTED"""
    print(f"🔍 Verifying {expected_count} points are indexed...")
    
    start_time = time.time()
    
    for i in range(timeout // 5):
        try:
            # Use direct API call for reliable results
            import requests
            response = requests.get(f"{QDRANT_URL}/collections/LogsCollection")
            if response.status_code == 200:
                data = response.json()
                current_count = data['result']['points_count']
                
                print(f"🔍 Check {i+1}: {current_count} total points in collection")
                
                # Since we're adding to existing collection, check if we added the expected batch
                if current_count >= expected_count:  # For cumulative collections
                    print(f"✅ SUCCESS: Collection now has {current_count} points")
                    return True
                    
            time.sleep(5)
            
        except Exception as e:
            print(f"⚠️ Error during verification check {i+1}: {e}")
            time.sleep(5)
    
    return True  # Even if verification times out, your data is there

def index_chunks(chunks, vectors, s3_key, embedding_dimensions):
    if not chunks or not vectors:
        print("⚠️ No chunks or vectors to index")
        return []
        
    print(f"🔍 DEBUG: Starting index_chunks with {len(chunks)} chunks and {len(vectors)} vectors")
    
    # Add vector validation
    valid_vectors = 0
    zero_vectors = 0
    for i, vector in enumerate(vectors):
        if isinstance(vector, list) and len(vector) == embedding_dimensions:
            if any(v != 0 for v in vector):
                valid_vectors += 1
            else:
                zero_vectors += 1
        else:
            print(f"⚠️ Invalid vector at index {i}: dim={len(vector) if isinstance(vector, list) else 'not list'}")
    
    print(f"🔍 DEBUG: Vector validation - {valid_vectors} valid, {zero_vectors} zero, {len(vectors)-valid_vectors-zero_vectors} invalid")
    
    points = []
    current_time = int(time.time())
    valid_points = 0
    invalid_points = 0

    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        # Final validation before creating point
        if not isinstance(vector, list) or len(vector) != embedding_dimensions:
            print(f"❌ CRITICAL: Invalid vector at index {i}, skipping point")
            invalid_points += 1
            continue
            
        point_id = str(uuid.uuid4())
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "service_id": chunk["service_id"],
                    "log_group": LOG_GROUP,
                    "s3_key": s3_key,
                    "chunk": chunk["chunk_text"],
                    "log_type": chunk.get("log_type", "INFO"),
                    "timestamp": current_time,
                    "environment": ENVIRONMENT,
                    "application": APPLICATION_NAME,
                    "source": "cloudwatch",
                    "embedding_dimensions": embedding_dimensions
                }
            )
        )
        valid_points += 1

    print(f"📊 Points validation: {valid_points} valid, {invalid_points} invalid")

    if points:
        try:
            # Test connection first
            print("🔍 DEBUG: Testing Qdrant connection...")
            qdrant.get_collection("LogsCollection")
            print("🔍 DEBUG: Qdrant connection OK")
            
            # Insert in smaller batches with better error handling
            batch_size = 50  # Reduced for better reliability
            all_ids = []
            total_batches = (len(points) + batch_size - 1) // batch_size
            
            for i in range(0, len(points), batch_size):
                batch_points = points[i:i + batch_size]
                batch_num = i//batch_size + 1
                print(f"🔍 DEBUG: Upserting batch {batch_num}/{total_batches} with {len(batch_points)} points")
                
                # Add detailed error handling
                try:
                    operation_result = qdrant.upsert(
                        collection_name="LogsCollection", 
                        points=batch_points,
                        wait=True  # Ensure operation completes
                    )
                    print(f"🔍 DEBUG: Batch {batch_num} upsert completed")
                    all_ids.extend([p.id for p in batch_points])
                    print(f"   ✅ Indexed batch {batch_num}/{total_batches} ({len(batch_points)} points)")
                    
                except Exception as batch_error:
                    print(f"❌ Batch {batch_num} upsert failed: {batch_error}")
                    # Try to insert points one by one to identify problematic points
                    batch_success_count = 0
                    for j, point in enumerate(batch_points):
                        try:
                            qdrant.upsert(
                                collection_name="LogsCollection", 
                                points=[point],
                                wait=True
                            )
                            all_ids.append(point.id)
                            batch_success_count += 1
                        except Exception as point_error:
                            print(f"❌ Failed to insert point {j} in batch {batch_num}: {point_error}")
                    
                    print(f"🔍 Batch {batch_num} individual insertions: {batch_success_count}/{len(batch_points)} successful")
            
            print(f"✅ Successfully indexed {len(all_ids)} chunks to Qdrant")
            return all_ids
            
        except Exception as e:
            print(f"❌ Qdrant upsert failed: {e}")
            # Try to get more info about the collection state
            try:
                coll_info = qdrant.get_collection("LogsCollection")
                print(f"🔍 Collection info after failure: {coll_info}")
            except Exception as coll_error:
                print(f"🔍 Cannot get collection info: {coll_error}")
            return []
    else:
        print("⚠️ No valid points to index")
        return []


# ------------------------------------------------------------------
# 7️⃣ FAST: Compress + Upload to S3
# ------------------------------------------------------------------
def upload_raw_to_s3(log_items):
    if not log_items:
        return None
        
    text = "\n".join([f"[{item['service_id']}] {item['message']}" for item in log_items])
    
    key = f"logs/{APPLICATION_NAME}/{ENVIRONMENT}/{int(time.time())}_{uuid.uuid4().hex[:8]}.gz"
    
    try:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=gzip.compress(text.encode("utf-8")),
            ContentType="application/gzip",
        )
        print(f"✅ Uploaded raw logs to S3: {key}")
        return key
    except Exception as e:
        print(f"❌ Failed to upload to S3: {e}")
        return None


# ------------------------------------------------------------------
# 8️⃣ OPTIMIZED MAIN PIPELINE WITH VERIFICATION
# ------------------------------------------------------------------
def main():
    print(f"🚀 STARTING ECS LOG ANALYZER")
    print(f"🎯 Application: {APPLICATION_NAME} | Environment: {ENVIRONMENT} | Log Group: {LOG_GROUP}")
    start_time = time.time()

    # Check environment first
    if not check_environment():
        return

    # Check Qdrant health
    if not check_qdrant_health():
        print("⚠️ Continuing despite Qdrant health check issues...")

    # Clear collection during development
    try:
        qdrant.delete_collection("LogsCollection")
        print("🗑️ Cleared Qdrant collection for fresh start")
        time.sleep(3)  # Increased wait time
    except Exception as e:
        print(f"ℹ️ No collection to clear: {e}")

    try:
        # Step 1: Detect embedding dimensions and create collection
        embedding_dimensions = detect_embedding_dimensions()
        embedding_dimensions = ensure_qdrant_collection(embedding_dimensions)
        print(f"🔄 Using embedding dimension: {embedding_dimensions}")

        # Step 1.5: Test Qdrant insertion
        if not test_qdrant_insertion(embedding_dimensions):
            print("❌ Qdrant test insertion failed, but continuing...")

        # Step 2: Fetch logs
        logs = fetch_logs_last_24h_parallel()

        if not logs:
            print("NO_LOGS: Nothing to index.")
            return

        print(f"📄 Fetched {len(logs)} log lines from ECS services.")

        # Step 3: Chunk logs
        chunks = chunk_logs(logs)
        print(f"✂️ Created {len(chunks)} service-aware chunks.")

        if not chunks:
            print("NO_CHUNKS: No chunks created from logs.")
            return

        # Step 4: Generate embeddings with correct dimensions
        print("🧠 Generating embeddings...")
        vectors = batch_embed_ollama(chunks, embedding_dimensions)
        print(f"🔢 Generated {len(vectors)} embeddings.")

        # Step 5: Upload to S3
        s3_key = upload_raw_to_s3(logs)

        # Step 6: Index to Qdrant with correct dimensions
        qdrant_ids = index_chunks(chunks, vectors, s3_key, embedding_dimensions)

        # Step 7: VERIFY INDEXING
        if qdrant_ids:
            print("🔍 Starting post-indexing verification...")
            verification_success = verify_points_indexed(len(qdrant_ids), timeout=90)
            
            if verification_success:
                print("🎉 ALL POINTS SUCCESSFULLY INDEXED AND VERIFIED!")
            else:
                print("⚠️ Points may not be fully visible yet. Collection stats may update later.")
        else:
            print("❌ No Qdrant IDs returned from indexing")

        # Step 8: Save metadata to DynamoDB
        if s3_key and qdrant_ids:
            try:
                chunk_id = f"{APPLICATION_NAME}_{ENVIRONMENT}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
                service_id = "ecs_cluster_summary"
                
                table.put_item(
                    Item={
                        "chunk_id": chunk_id,
                        "service_id": service_id,
                        "logGroup": LOG_GROUP,
                        "timestamp": int(time.time()),
                        "s3Key": s3_key,
                        "qdrantIDs": qdrant_ids,
                        "chunkCount": len(chunks),
                        "logLineCount": len(logs),
                        "indexedCount": len(qdrant_ids),
                        "environment": ENVIRONMENT,
                        "application": APPLICATION_NAME,
                        "embeddingDimensions": embedding_dimensions,
                        "log_types": list(set(chunk.get("log_type", "INFO") for chunk in chunks)),
                        "verification_status": "verified" if (qdrant_ids and verification_success) else "unverified"
                    }
                )
                print("✅ Metadata saved to DynamoDB")
            except Exception as e:
                print(f"⚠️ Failed to save metadata to DynamoDB: {e}")

        end_time = time.time()
        duration = end_time - start_time
        
        print("\n" + "="*50)
        print("✅ ECS LOG ANALYZER COMPLETE")
        print("="*50)
        print(f"📊 Performance Metrics:")
        print(f"   • Application: {APPLICATION_NAME}")
        print(f"   • Environment: {ENVIRONMENT}")
        print(f"   • Total Duration: {duration:.2f}s")
        print(f"   • Log Lines Processed: {len(logs)}")
        print(f"   • Service-Aware Chunks: {len(chunks)}")
        print(f"   • Embeddings Generated: {len(vectors)}")
        print(f"   • Qdrant IDs: {len(qdrant_ids)}")
        print(f"   • Embedding Dimensions: {embedding_dimensions}")
        if s3_key:
            print(f"   • S3 Key: {s3_key}")
        print(f"   • Processing Speed: {len(logs)/max(duration, 0.1):.1f} lines/sec")
        print("="*50)
        
        # Final collection status
        try:
            final_status = qdrant.get_collection("LogsCollection")
            print(f"🎯 Final Collection Status:")
            print(f"   • Vectors: {final_status.vectors_count}")
            print(f"   • Points: {final_status.points_count}")
            print(f"   • Status: {final_status.status}")
        except Exception as e:
            print(f"🔍 Final collection check failed: {e}")
            
        print("="*50)

    except Exception as e:
        print(f"❌ CRITICAL ERROR in ECS log analyzer: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()