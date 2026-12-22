"""Qdrant Cloud adapter for vector search and stored chunk payloads."""

from config import (
    QDRANT_API_KEY,
    QDRANT_URL,
    VECTOR_COLLECTION_NAME,
)

_client = None


def _new_client():
    from qdrant_client import QdrantClient

    if not QDRANT_URL:
        raise RuntimeError("Set QDRANT_URL before starting the Qdrant-backed app.")
    return QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY or None,
        timeout=120,
    )


def get_client():
    global _client
    if _client is None:
        _client = _new_client()
    return _client


def _qdrant_models():
    from qdrant_client import models

    return models


def _collection(name: str | None) -> str:
    """None means the app's live collection; evaluation runs pass their own."""
    return name or VECTOR_COLLECTION_NAME


def _ensure_qdrant_payload_indexes(client, collection: str | None = None) -> None:
    models = _qdrant_models()
    payload_schema = client.get_collection(_collection(collection)).payload_schema or {}
    for field_name in ("metadata.doc_type", "metadata.doc_id"):
        if field_name not in payload_schema:
            client.create_payload_index(
                collection_name=_collection(collection),
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )


def _ensure_qdrant_collection(vector_size: int, collection: str | None = None) -> None:
    client = get_client()
    if not client.collection_exists(_collection(collection)):
        models = _qdrant_models()
        client.create_collection(
            collection_name=_collection(collection),
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
    _ensure_qdrant_payload_indexes(client, collection)


def _qdrant_filter(where: dict | None):
    if not where:
        return None

    models = _qdrant_models()
    conditions = []
    for field, expected in where.items():
        payload_key = f"metadata.{field}"
        if isinstance(expected, dict) and "$in" in expected:
            match = models.MatchAny(any=expected["$in"])
        elif isinstance(expected, dict) and "$eq" in expected:
            match = models.MatchValue(value=expected["$eq"])
        elif isinstance(expected, dict):
            raise ValueError(f"Unsupported vector-store filter for {field}: {expected}")
        else:
            match = models.MatchValue(value=expected)
        conditions.append(models.FieldCondition(key=payload_key, match=match))
    return models.Filter(must=conditions)


def add_chunks(ids: list[str], embeddings: list[list[float]],
                documents: list[str], metadatas: list[dict],
                collection: str | None = None) -> None:
    if not ids:
        return
    models = _qdrant_models()
    _ensure_qdrant_collection(len(embeddings[0]), collection)
    get_client().upsert(
        collection_name=_collection(collection),
        points=[
            models.PointStruct(
                id=chunk_id,
                vector=embedding,
                payload={"document": document, "metadata": metadata},
            )
            for chunk_id, embedding, document, metadata in zip(
                ids, embeddings, documents, metadatas
            )
        ],
        wait=True,
    )


def search(query_embedding: list[float], k: int = 5, where: dict | None = None,
           collection: str | None = None) -> dict:
    client = get_client()
    if k <= 0 or not client.collection_exists(_collection(collection)):
        return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    _ensure_qdrant_payload_indexes(client, collection)
    response = client.query_points(
        collection_name=_collection(collection),
        query=query_embedding,
        query_filter=_qdrant_filter(where),
        limit=k,
        with_payload=True,
    )
    points = response.points
    return {
        "ids": [[str(point.id) for point in points]],
        "documents": [[(point.payload or {}).get("document", "") for point in points]],
        "metadatas": [[(point.payload or {}).get("metadata", {}) for point in points]],
        "distances": [[1.0 - float(point.score or 0.0) for point in points]],
    }


def collection_count(collection: str | None = None) -> int:
    client = get_client()
    if not client.collection_exists(_collection(collection)):
        return 0
    return client.count(collection_name=_collection(collection), exact=True).count


def list_documents() -> list[dict]:
    client = get_client()
    if not client.collection_exists(VECTOR_COLLECTION_NAME):
        return []

    documents = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=VECTOR_COLLECTION_NAME,
            offset=offset,
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            metadata = (point.payload or {}).get("metadata", {})
            doc_id = metadata.get("doc_id")
            if not doc_id:
                continue
            source_path = str(metadata.get("source_path", "Unknown document"))
            filename = source_path.replace("\\", "/").rsplit("/", 1)[-1]
            document = documents.setdefault(
                doc_id,
                {"document": filename, "topic": metadata.get("topic", ""), "chunks": 0, "types": set()},
            )
            document["chunks"] += 1
            if metadata.get("doc_type"):
                document["types"].add(metadata["doc_type"])
        if offset is None:
            break

    return [
        {**document, "types": ", ".join(sorted(document["types"]))}
        for document in sorted(documents.values(), key=lambda item: item["document"].casefold())
    ]


def reset_collection(collection: str | None = None) -> None:
    """Danger: wipes the vector index. Handy while iterating."""
    client = get_client()
    if client.collection_exists(_collection(collection)):
        client.delete_collection(_collection(collection))


def delete_documents(doc_ids: list[str]) -> None:
    """Delete vectors belonging to the supplied document ids."""
    if not doc_ids:
        return
    client = get_client()
    if not client.collection_exists(VECTOR_COLLECTION_NAME):
        return
    _ensure_qdrant_payload_indexes(client)
    models = _qdrant_models()
    client.delete(
        collection_name=VECTOR_COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=_qdrant_filter({"doc_id": {"$in": doc_ids}})
        ),
        wait=True,
    )


def all_chunks(collection: str | None = None) -> list[dict]:
    """Every chunk of a collection with its vector (for the in-memory hybrid index)."""
    client = get_client()
    if not client.collection_exists(_collection(collection)):
        return []
    chunks, offset = [], None
    while True:
        points, offset = client.scroll(collection_name=_collection(collection), offset=offset, limit=256,
                                       with_payload=True, with_vectors=True)
        for point in points:
            payload = point.payload or {}
            chunks.append({"id": str(point.id), "document": payload.get("document", ""),
                           "metadata": payload.get("metadata", {}), "vector": list(point.vector)})
        if offset is None:
            return chunks
