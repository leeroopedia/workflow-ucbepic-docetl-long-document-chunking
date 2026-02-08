"""
Gather operation for enriching chunks with peripheral context.

After splitting, each chunk is an isolated fragment. The gather operation
adds surrounding context — content from adjacent chunks, document-level
metadata, and hierarchical headers — so the LLM can process each chunk
with sufficient background information.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


class GatherOperation:
    """Enriches chunks with peripheral context from adjacent chunks.

    Groups chunks by document ID, orders them, and renders each chunk
    with configurable amounts of previous and next context.

    Args:
        content_key: The field containing chunk text (e.g., "content_chunk").
        doc_id_key: The field containing the document UUID (e.g., "split_id").
        order_key: The field containing the chunk order number.
        peripheral_chunks: Configuration for how much context to include.
            Example::

                {
                    "previous": {"tail": {"count": 1}},
                    "next": {"head": {"count": 1}}
                }

        doc_header_key: Optional field containing hierarchical headers.
        main_chunk_start: Marker string for main chunk start.
        main_chunk_end: Marker string for main chunk end.
    """

    def __init__(
        self,
        content_key: str,
        doc_id_key: str,
        order_key: str,
        peripheral_chunks: dict[str, Any] | None = None,
        doc_header_key: str | None = None,
        main_chunk_start: str = "--- Begin Main Chunk ---",
        main_chunk_end: str = "--- End Main Chunk ---",
    ) -> None:
        self.content_key = content_key
        self.doc_id_key = doc_id_key
        self.order_key = order_key
        self.peripheral_chunks = peripheral_chunks or {}
        self.doc_header_key = doc_header_key
        self.main_chunk_start = main_chunk_start
        self.main_chunk_end = main_chunk_end

    def execute(self, input_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Execute the gather operation on chunked documents.

        Args:
            input_data: List of chunk dicts from a split operation.

        Returns:
            A list of chunk dicts, each with an added
            ``{content_key}_rendered`` field containing the chunk text
            surrounded by peripheral context.
        """
        # Group chunks by document ID
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in input_data:
            doc_id = item[self.doc_id_key]
            grouped.setdefault(doc_id, []).append(item)

        results: list[dict[str, Any]] = []

        for doc_id, chunks in grouped.items():
            chunks.sort(key=lambda x: x[self.order_key])

            for i, chunk in enumerate(chunks):
                rendered = self._render_chunk_with_context(chunks, i)
                result = chunk.copy()
                result[f"{self.content_key}_rendered"] = rendered
                results.append(result)

            logger.info(
                "Gathered context for %d chunks (doc_id=%s).",
                len(chunks),
                doc_id,
            )

        return results

    def _render_chunk_with_context(
        self,
        chunks: list[dict[str, Any]],
        current_index: int,
    ) -> str:
        """Render a chunk with its peripheral context and headers.

        Args:
            chunks: All chunks for one document, sorted by order.
            current_index: Index of the chunk to render.

        Returns:
            The rendered text with context markers.
        """
        if not self.peripheral_chunks:
            return chunks[current_index][self.content_key]

        parts: list[str] = ["--- Previous Context ---"]

        # Previous context
        parts.extend(
            self._process_peripheral(
                chunks[:current_index],
                self.peripheral_chunks.get("previous", {}),
            )
        )
        parts.append("--- End Previous Context ---\n")

        # Header hierarchy
        main_chunk = chunks[current_index]
        headers = self._render_hierarchy_headers(main_chunk, chunks[: current_index + 1])
        if headers:
            parts.append(headers)

        # Main chunk
        parts.append(self.main_chunk_start)
        parts.append(main_chunk[self.content_key])
        parts.append(self.main_chunk_end)

        # Next context
        parts.append("\n--- Next Context ---")
        parts.extend(
            self._process_peripheral(
                chunks[current_index + 1 :],
                self.peripheral_chunks.get("next", {}),
            )
        )
        parts.append("--- End Next Context ---")

        return "\n".join(parts)

    def _process_peripheral(
        self,
        chunks: list[dict[str, Any]],
        config: dict[str, Any],
    ) -> list[str]:
        """Process peripheral chunks according to head/tail/middle config.

        Args:
            chunks: The adjacent chunks (previous or next).
            config: Configuration specifying head, tail, and middle sections.

        Returns:
            List of rendered context strings.
        """
        if not chunks or not config:
            return []

        head_count = int(config.get("head", {}).get("count", 0))
        tail_count = int(config.get("tail", {}).get("count", 0))
        total = len(chunks)

        processed: list[str] = []
        skip_chars = 0
        in_skip = False

        for i, chunk in enumerate(chunks):
            if i < head_count:
                section = "head"
            elif i >= total - tail_count:
                section = "tail"
            elif "middle" in config:
                section = "middle"
            else:
                skip_chars += len(chunk[self.content_key])
                in_skip = True
                continue

            if in_skip:
                processed.append(f"[... {skip_chars} characters skipped ...]")
                in_skip = False
                skip_chars = 0

            section_config = config.get(section, {})
            section_content_key = section_config.get("content_key", self.content_key)
            is_summary = section_content_key != self.content_key
            suffix = " (Summary)" if is_summary else ""

            processed.append(f"[Chunk {chunk[self.order_key]}{suffix}]")
            processed.append(str(chunk[section_content_key]))

        if in_skip:
            processed.append(f"[... {skip_chars} characters skipped ...]")

        return processed

    def _render_hierarchy_headers(
        self,
        current_chunk: dict[str, Any],
        chunks_up_to_current: list[dict[str, Any]],
    ) -> str:
        """Render the header hierarchy for the current chunk.

        Args:
            current_chunk: The chunk being rendered.
            chunks_up_to_current: All chunks up to and including current.

        Returns:
            A string with the current section path, or empty string.
        """
        if not self.doc_header_key:
            return ""

        current_headers = current_chunk.get(self.doc_header_key, [])
        if not current_headers:
            return ""

        # Find highest level in current chunk
        highest_level = float("inf")
        for header_info in current_headers:
            level = header_info.get("level")
            if level is not None and level < highest_level:
                highest_level = level

        if highest_level == float("inf"):
            highest_level = None

        # Build hierarchy from all preceding chunks
        hierarchy: dict[int, str | None] = {}
        for chunk in chunks_up_to_current:
            for header_info in chunk.get(self.doc_header_key, []):
                header = header_info.get("header")
                level = header_info.get("level")
                if header and level:
                    hierarchy[level] = header
                    for lower in range(level + 1, max(hierarchy.keys(), default=level) + 1):
                        if lower in hierarchy:
                            hierarchy[lower] = None

        rendered = [
            f"{'#' * level} {header}"
            for level, header in sorted(hierarchy.items())
            if header is not None and (highest_level is None or level < highest_level)
        ]
        path = " > ".join(rendered)
        return f"_Current Section:_ {path}" if path else ""
