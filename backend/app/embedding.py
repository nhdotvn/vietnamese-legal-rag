import math
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from app.openrouter import openrouter_client
from app.observability import traced, remaining_timeout, record_usage
from app.retrieval_trace import record_retrieval


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "openai/text-embedding-3-small",
)
EMBEDDING_DIMENSIONS = int(
    os.getenv("EMBEDDING_DIMENSIONS", "1536")
)


@traced("provider.embedding")
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Create one vector per text in input order."""
    if not texts:
        raise ValueError("Danh sách văn bản không được rỗng.")

    if any(not text.strip() for text in texts):
        raise ValueError("Văn bản dùng để embedding không được rỗng.")

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Chưa cấu hình OPENROUTER_API_KEY trong .env.")

    with openrouter_client(
        OpenAI, api_key=api_key,
        base_url=os.getenv(
            "OPENROUTER_BASE_URL",
            "https://openrouter.ai/api/v1",
        ),
        timeout=remaining_timeout(30.0),
        max_retries=0,
    ) as client:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
            dimensions=EMBEDDING_DIMENSIONS,
            encoding_format="float",
        )

    usage = getattr(response, "usage", None)
    record_usage(EMBEDDING_MODEL, getattr(usage, "prompt_tokens", None))
    record_retrieval("embedding_usage", model=EMBEDDING_MODEL,
                     prompt_tokens=getattr(usage, "prompt_tokens", None),
                     total_tokens=getattr(usage, "total_tokens", None))

    items = sorted(response.data, key=lambda item: item.index)

    if [item.index for item in items] != list(range(len(texts))):
        raise RuntimeError(
            "API trả về số lượng hoặc thứ tự embedding không hợp lệ."
        )

    vectors = []

    for item in items:
        vector = item.embedding

        if len(vector) != EMBEDDING_DIMENSIONS:
            raise RuntimeError(
                f"Vector có {len(vector)} chiều; "
                f"mong đợi {EMBEDDING_DIMENSIONS}."
            )

        if not all(math.isfinite(value) for value in vector):
            raise RuntimeError("Vector chứa giá trị không hợp lệ.")

        vectors.append(vector)

    return vectors
