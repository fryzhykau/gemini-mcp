"""Text embeddings tool using Gemini."""

from typing import List, Literal, Union

from google import genai
from pydantic import BaseModel, Field

from ..utils import get_client


class EmbeddingsParams(BaseModel):
    """Parameters for text embeddings."""
    text: Union[str, List[str]] = Field(
        ...,
        description="Text to embed (string or list of strings)"
    )
    model: str = Field(
        default="text-embedding-004",
        description="Embedding model to use"
    )
    task_type: Literal[
        "retrieval_query",
        "retrieval_document",
        "semantic_similarity",
        "classification",
        "clustering"
    ] = Field(
        default="retrieval_document",
        description="Type of task for embedding optimization"
    )


# Map task types to API enum values
TASK_TYPE_MAP = {
    "retrieval_query": "RETRIEVAL_QUERY",
    "retrieval_document": "RETRIEVAL_DOCUMENT",
    "semantic_similarity": "SEMANTIC_SIMILARITY",
    "classification": "CLASSIFICATION",
    "clustering": "CLUSTERING",
}


async def generate_embeddings(
    text: Union[str, List[str]],
    model: str = "text-embedding-004",
    task_type: Literal[
        "retrieval_query",
        "retrieval_document",
        "semantic_similarity",
        "classification",
        "clustering"
    ] = "retrieval_document",
) -> dict:
    """
    Generate text embeddings using Gemini.

    Args:
        text: Text to embed (string or list of strings)
        model: Embedding model (default: text-embedding-004)
        task_type: Type of task for embedding optimization

    Returns:
        Dictionary with embedding vector(s) and metadata
    """
    client = get_client()

    # Normalize input to list
    texts = [text] if isinstance(text, str) else text
    is_single = isinstance(text, str)

    # Map task type to API value
    api_task_type = TASK_TYPE_MAP.get(task_type, "RETRIEVAL_DOCUMENT")

    # Generate embeddings
    result = client.models.embed_content(
        model=model,
        contents=texts,
        config=genai.types.EmbedContentConfig(task_type=api_task_type),
    )

    embeddings = [e.values for e in result.embeddings]

    return {
        "embeddings": embeddings[0] if is_single else embeddings,
        "model": model,
        "task_type": task_type,
        "dimensions": len(embeddings[0]) if embeddings else 0,
        "count": 1 if is_single else len(embeddings),
    }
