#!/usr/bin/env python3
"""
Assess document lengths and recommend chunking parameters.

Analyzes a dataset to determine whether documents exceed LLM context
windows and suggests appropriate chunk sizes.

Usage:
    python scripts/assess_documents.py --data examples/sample_data.json --key extracted_text
    python scripts/assess_documents.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.token_counter import assess_documents, estimate_chunk_sizes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to the JSON data file to assess.",
    )
    parser.add_argument(
        "--key",
        type=str,
        default="extracted_text",
        help="The document field containing the text to measure.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="Model name for tokenizer selection.",
    )
    parser.add_argument(
        "--context-limit",
        type=int,
        default=128_000,
        help="Target LLM context window size in tokens.",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error("Data file not found: %s", args.data)
        sys.exit(1)

    with open(data_path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    if not isinstance(documents, list):
        logger.error("Expected a JSON array of document objects.")
        sys.exit(1)

    # Assess documents
    print("=" * 60)
    print("Document Length Assessment")
    print("=" * 60)

    stats = assess_documents(
        documents,
        text_key=args.key,
        model=args.model,
        context_limit=args.context_limit,
    )

    for stat_key, value in stats.items():
        label = stat_key.replace("_", " ").title()
        print(f"  {label}: {value}")

    print()

    # Recommend chunk sizes
    print("Recommended Chunk Sizes (tokens):")
    sizes = estimate_chunk_sizes(
        documents,
        text_key=args.key,
        model=args.model,
        context_limit=args.context_limit,
    )
    for i, size in enumerate(sizes, start=1):
        print(f"  Option {i}: {size:,} tokens")

    print()
    if stats.get("chunking_recommended"):
        print("Recommendation: Chunking IS recommended for this dataset.")
    else:
        print("Recommendation: Chunking may NOT be necessary for this dataset.")


if __name__ == "__main__":
    main()
