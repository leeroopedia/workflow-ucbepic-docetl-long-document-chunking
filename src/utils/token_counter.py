"""
Token counting and chunk size estimation utilities.

Provides functions to count tokens in text fields and recommend
appropriate chunk sizes based on document length distributions.
"""

import logging
import statistics
from typing import Any

import tiktoken

logger = logging.getLogger(__name__)


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count the number of tokens in a text string.

    Args:
        text: The text to tokenize.
        model: The model name used to select the tokenizer. Defaults to "gpt-4o".

    Returns:
        The number of tokens in the text.
    """
    try:
        encoder = tiktoken.encoding_for_model(model.split("/")[-1])
    except KeyError:
        encoder = tiktoken.encoding_for_model("gpt-4o")
    return len(encoder.encode(text))


def assess_documents(
    documents: list[dict[str, Any]],
    text_key: str,
    model: str = "gpt-4o",
    context_limit: int = 128_000,
) -> dict[str, Any]:
    """Assess a dataset of documents and report token statistics.

    Args:
        documents: List of document dicts.
        text_key: The key containing the text field to measure.
        model: Model name for tokenizer selection.
        context_limit: The target LLM context window size in tokens.

    Returns:
        A dict with token statistics and a recommendation on whether
        chunking is needed.
    """
    token_counts = []
    for doc in documents:
        if text_key not in doc:
            logger.warning("Document missing key '%s', skipping.", text_key)
            continue
        token_counts.append(count_tokens(doc[text_key], model))

    if not token_counts:
        return {"error": "No documents found with the specified text key."}

    exceeds_limit = sum(1 for c in token_counts if c > context_limit)
    pct_exceeding = exceeds_limit / len(token_counts) * 100

    stats = {
        "total_documents": len(token_counts),
        "min_tokens": min(token_counts),
        "max_tokens": max(token_counts),
        "mean_tokens": int(statistics.mean(token_counts)),
        "median_tokens": int(statistics.median(token_counts)),
        "documents_exceeding_context": exceeds_limit,
        "pct_exceeding_context": round(pct_exceeding, 1),
        "context_limit": context_limit,
        "chunking_recommended": pct_exceeding >= 12 or max(token_counts) > 50_000,
    }
    return stats


def estimate_chunk_sizes(
    documents: list[dict[str, Any]],
    text_key: str,
    model: str = "gpt-4o",
    context_limit: int = 128_000,
    num_sizes: int = 5,
) -> list[int]:
    """Generate a range of recommended chunk sizes for the dataset.

    Produces chunk sizes that span from small (many chunks per document)
    to large (few chunks per document), all fitting within the context limit.

    Args:
        documents: List of document dicts.
        text_key: The key containing the text field.
        model: Model name for tokenizer selection.
        context_limit: The target LLM context window size in tokens.
        num_sizes: Number of chunk size recommendations to generate.

    Returns:
        A sorted list of recommended chunk sizes in tokens.
    """
    token_counts = []
    for doc in documents:
        if text_key in doc:
            token_counts.append(count_tokens(doc[text_key], model))

    if not token_counts:
        return [context_limit // 4]

    max_tokens = max(token_counts)
    # Chunk sizes should be less than context limit with room for prompt overhead
    max_chunk = min(max_tokens, int(context_limit * 0.8))
    min_chunk = max(1000, max_chunk // 20)

    if num_sizes == 1:
        return [max_chunk // 2]

    step = (max_chunk - min_chunk) / (num_sizes - 1)
    sizes = [int(min_chunk + step * i) for i in range(num_sizes)]
    return sorted(set(sizes))
