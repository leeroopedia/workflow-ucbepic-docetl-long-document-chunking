"""
Split operation for dividing documents into manageable chunks.

Supports two splitting methods:
  - token_count: Fixed-size chunks based on token count.
  - delimiter: Split on a specific string pattern (e.g., paragraph breaks).

Each chunk receives a unique document ID and sequential chunk number
for use in downstream gather, map, and reduce operations.
"""

import logging
import uuid
from typing import Any

import tiktoken

logger = logging.getLogger(__name__)


class SplitOperation:
    """Splits documents into chunks by token count or delimiter.

    Args:
        split_key: The document field containing text to split.
        method: Splitting method — "token_count" or "delimiter".
        method_kwargs: Method-specific parameters.
            For token_count: {"num_tokens": int}
            For delimiter: {"delimiter": str, "num_splits_to_group": int (optional)}
        name: Operation name, used to prefix output field names.
        model: Model name for tiktoken tokenizer selection.
    """

    def __init__(
        self,
        split_key: str,
        method: str,
        method_kwargs: dict[str, Any],
        name: str = "split",
        model: str = "gpt-4o",
    ) -> None:
        if method not in ("token_count", "delimiter"):
            raise ValueError(
                f"Invalid method '{method}'. Must be 'token_count' or 'delimiter'."
            )

        if method == "token_count":
            num_tokens = method_kwargs.get("num_tokens")
            if num_tokens is None or num_tokens <= 0:
                raise ValueError("'num_tokens' must be a positive integer.")

        if method == "delimiter" and "delimiter" not in method_kwargs:
            raise ValueError("'delimiter' is required for the delimiter method.")

        self.split_key = split_key
        self.method = method
        self.method_kwargs = method_kwargs
        self.name = name

        try:
            self.encoder = tiktoken.encoding_for_model(model.split("/")[-1])
        except KeyError:
            self.encoder = tiktoken.encoding_for_model("gpt-4o")

    def execute(self, input_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Split each document into chunks.

        Args:
            input_data: List of document dicts. Each must contain the field
                specified by ``split_key``.

        Returns:
            A list of chunk dicts. Each chunk includes the original document
            fields plus:
              - ``{split_key}_chunk``: The chunk text.
              - ``{name}_id``: A UUID identifying the source document.
              - ``{name}_chunk_num``: The 1-based chunk index.
              - ``{name}_num_chunks``: Total number of chunks for the document.
        """
        results: list[dict[str, Any]] = []

        for item in input_data:
            if self.split_key not in item:
                raise KeyError(
                    f"Split key '{self.split_key}' not found in document."
                )

            content = item[self.split_key]
            doc_id = str(uuid.uuid4())

            if self.method == "token_count":
                chunks = self._split_by_tokens(content)
            else:
                chunks = self._split_by_delimiter(content)

            num_chunks = len(chunks)
            for chunk_num, chunk_text in enumerate(chunks, start=1):
                result = item.copy()
                result.update(
                    {
                        f"{self.split_key}_chunk": chunk_text,
                        f"{self.name}_id": doc_id,
                        f"{self.name}_chunk_num": chunk_num,
                        f"{self.name}_num_chunks": num_chunks,
                    }
                )
                results.append(result)

            logger.info(
                "Document split into %d chunks (doc_id=%s).", num_chunks, doc_id
            )

        return results

    def _split_by_tokens(self, content: str) -> list[str]:
        """Split content into fixed-size token chunks."""
        num_tokens = self.method_kwargs["num_tokens"]
        tokens = self.encoder.encode(content)
        chunks = []
        for i in range(0, len(tokens), num_tokens):
            chunk_tokens = tokens[i : i + num_tokens]
            chunks.append(self.encoder.decode(chunk_tokens))
        return chunks

    def _split_by_delimiter(self, content: str) -> list[str]:
        """Split content on a delimiter, optionally grouping splits."""
        delimiter = self.method_kwargs["delimiter"]
        num_splits_to_group = self.method_kwargs.get("num_splits_to_group", 1)
        parts = [p for p in content.split(delimiter) if p.strip()]
        chunks = []
        for i in range(0, len(parts), num_splits_to_group):
            grouped = parts[i : i + num_splits_to_group]
            chunks.append(delimiter.join(grouped).strip())
        return chunks
