import os
import json
import gzip
import time
import uuid
import boto3
import requests
import qdrant_client
from datetime import datetime, timedelta
from qdrant_client.http.models import VectorParams, Distance, PointStruct

logs_client = boto3.client("logs")
s3 = boto3.client("s3")
dynamodb = boto3.resource("dynamodb")

# Environment variables
LOG_GROUP = os.getenv("LOG_GROUP")
S3_BUCKET = os.getenv("S3_BUCKET")
QDRANT_URL = os.getenv("QDRANT_URL")
DDB_TABLE = os.getenv("DDB_TABLE")

# Ollama endpoint (MUST be reachable by Lambda — PrivateLink or VPC)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434/api/embeddings")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "nomic-embed-text")  # vector size 1024

# Initialize Qdrant + DynamoDB
qdrant = qdrant_client.QdrantClient(url=QDRANT_URL)
table = dynamodb.Table(DDB_TABLE)


# -----------------------------
# Retrieve logs from CloudWatch
# -----------------------------
def get_logs_last_n_minutes(minutes=60):
    end = int(time.time()) * 1000
    start = end - (minutes * 60 * 1000)

    logs = logs_client.filter_log_events(
        logGroupName=LOG_GROUP,
        startTime=start,
        endTime=end,
        interleaved=True,
    )
    return [e["message"] for e in logs.get("events", [])]


# -----------------------------
# Break logs into chunks
# -----------------------------
def chunk_text(log_lines, max_chars=2000):
    chunks = []
    buffer = ""

    for line in log_lines:
        if len(buffer) + len(line) < max_chars:
            buffer += line + "\n"
        else:
            chunks.append(buffer)
            buffer = line + "\n"

    if buffer:
        chunks.append(buffer)

    return chunks


# -----------------------------
# Upload compressed logs to S3
# -----------------------------
def compress_and_upload_to_s3(raw_text):
    key = f"logs/{LOG_GROUP.strip('/').replace('/', '_')}/{uuid.uuid4()}.gz"
    compressed = gzip.compress(raw_text.encode("utf-8"))

    s3.put_object(
        Bucket=S3_BUCKET,
        Key=key,
        Body=compressed,
        ContentType="application/gzip",
    )
    return key


# -----------------------------
# Ensure Qdrant collection
# -----------------------------
def create_qdrant_collection(collection="LogsCollection"):
    try:
        qdrant.get_collection(collection)
    except:
        qdrant.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )


# -----------------------------
# Generate embeddings using Ollama
# -----------------------------
def embed_text_ollama(text):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": text
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        data = response.json()
        return data["embedding"]
    except Exception as e:
        print("Error calling Ollama:", str(e))
        raise


# -----------------------------
# Index logs into Qdrant
# -----------------------------
def index_chunks_into_qdrant(chunks, s3_key):
    create_qdrant_collection("LogsCollection")

    points = []
    for chunk in chunks:
        vector = embed_text_ollama(chunk)     # 🍀 OLLAMA EMBEDDING HERE
        point_id = str(uuid.uuid4())

        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "log_group": LOG_GROUP,
                    "s3_key": s3_key,
                    "chunk": chunk,
                    "timestamp": int(time.time()),
                },
            )
        )

    qdrant.upsert(collection_name="LogsCollection", points=points)
    return [p.id for p in points]


# -----------------------------
# Save metadata into DynamoDB
# -----------------------------
def save_metadata_to_dynamodb(s3_key, qdrant_ids):
    table.put_item(
        Item={
            "logGroup": LOG_GROUP,
            "timestamp": int(time.time()),
            "s3Key": s3_key,
            "qdrantIDs": qdrant_ids,
        }
    )


# -----------------------------
# Lambda Handler
# -----------------------------
def lambda_handler(event, context):
    print(f"Reading logs for {LOG_GROUP}")

    logs = get_logs_last_n_minutes(60)

    if not logs:
        print("NO LOGS FOUND")
        return {"status": "NO_LOGS"}

    chunks = chunk_text(logs)
    raw = "\n".join(logs)

    s3_key = compress_and_upload_to_s3(raw)
    qdrant_ids = index_chunks_into_qdrant(chunks, s3_key)
    save_metadata_to_dynamodb(s3_key, qdrant_ids)

    return {
        "status": "OK",
        "s3Key": s3_key,
        "indexedChunks": len(chunks),
        "qdrantIDs": qdrant_ids,
    }
