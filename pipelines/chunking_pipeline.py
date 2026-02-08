"""
Orchestrates the full split-gather-map-reduce pipeline.

This module ties together the individual operations into a single
pipeline that can process long documents end-to-end. It also
generates the equivalent DocETL YAML configuration for use with
the ``docetl`` CLI.
"""

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from src.operations.gather import GatherOperation
from src.operations.split import SplitOperation
from src.utils.token_counter import assess_documents

logger = logging.getLogger(__name__)


class ChunkingPipeline:
    """End-to-end pipeline for long document chunking.

    Executes the following stages:
      1. Assess document lengths
      2. Split documents into chunks
      3. Gather peripheral context for each chunk
      4. (External) Process each chunk via LLM map operation
      5. (External) Reduce chunk results via LLM reduce operation

    Steps 4 and 5 require LLM API calls and are best executed through
    the DocETL YAML pipeline. This class handles stages 1-3 locally
    and generates the full YAML config for stages 4-5.

    Args:
        config: Pipeline configuration dict. See ``config/pipeline_config.yaml``
            for the expected structure.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.split_key: str = config["split"]["split_key"]
        self.split_name: str = config["split"].get("name", "split")
        self.model: str = config.get("model", "gpt-4o")
        self.context_limit: int = config.get("context_limit", 128_000)

    def load_data(self, path: str) -> list[dict[str, Any]]:
        """Load documents from a JSON file.

        Args:
            path: Path to a JSON file containing a list of document dicts.

        Returns:
            The loaded list of documents.
        """
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("Expected a JSON array of document objects.")

        logger.info("Loaded %d documents from %s.", len(data), path)
        return data

    def assess(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        """Assess whether documents need chunking.

        Args:
            documents: The loaded document dataset.

        Returns:
            A statistics dict with token counts and a recommendation.
        """
        stats = assess_documents(
            documents,
            text_key=self.split_key,
            model=self.model,
            context_limit=self.context_limit,
        )
        logger.info("Assessment: %s", json.dumps(stats, indent=2))
        return stats

    def split(self, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Split documents into chunks.

        Args:
            documents: The loaded document dataset.

        Returns:
            A list of chunk dicts.
        """
        split_cfg = self.config["split"]
        op = SplitOperation(
            split_key=split_cfg["split_key"],
            method=split_cfg["method"],
            method_kwargs=split_cfg["method_kwargs"],
            name=split_cfg.get("name", "split"),
            model=split_cfg.get("model", self.model),
        )
        chunks = op.execute(documents)
        logger.info("Split produced %d chunks from %d documents.", len(chunks), len(documents))
        return chunks

    def gather(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Enrich chunks with peripheral context.

        Args:
            chunks: The output of the split stage.

        Returns:
            Chunks with an added rendered context field.
        """
        gather_cfg = self.config["gather"]
        op = GatherOperation(
            content_key=gather_cfg["content_key"],
            doc_id_key=gather_cfg["doc_id_key"],
            order_key=gather_cfg["order_key"],
            peripheral_chunks=gather_cfg.get("peripheral_chunks"),
            doc_header_key=gather_cfg.get("doc_header_key"),
        )
        enriched = op.execute(chunks)
        logger.info("Gather enriched %d chunks with context.", len(enriched))
        return enriched

    def run_local(self, data_path: str) -> list[dict[str, Any]]:
        """Run the local stages of the pipeline (assess, split, gather).

        Args:
            data_path: Path to the input JSON data file.

        Returns:
            Enriched chunks ready for LLM processing.
        """
        documents = self.load_data(data_path)

        stats = self.assess(documents)
        if not stats.get("chunking_recommended", True):
            logger.warning(
                "Chunking may not be necessary for this dataset. "
                "Proceeding anyway based on configuration."
            )

        chunks = self.split(documents)
        enriched = self.gather(chunks)
        return enriched

    def save_chunks(
        self,
        chunks: list[dict[str, Any]],
        output_path: str,
    ) -> None:
        """Save enriched chunks to a JSON file.

        Args:
            chunks: The enriched chunk data.
            output_path: Destination file path.
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        logger.info("Saved %d chunks to %s.", len(chunks), output_path)

    def generate_yaml(self) -> str:
        """Generate a complete DocETL YAML pipeline configuration.

        Returns:
            A YAML string that can be used with ``docetl run``.
        """
        split_cfg = self.config["split"]
        gather_cfg = self.config["gather"]
        map_cfg = self.config["map"]
        reduce_cfg = self.config["reduce"]

        pipeline = {
            "default_model": self.model,
            "datasets": {
                "input_data": {
                    "type": self.config.get("input_type", "json"),
                    "path": self.config.get("input_path", "data/input.json"),
                }
            },
            "operations": [
                {
                    "name": split_cfg.get("name", "split_doc"),
                    "type": "split",
                    "split_key": split_cfg["split_key"],
                    "method": split_cfg["method"],
                    "method_kwargs": split_cfg["method_kwargs"],
                },
                {
                    "name": gather_cfg.get("name", "gather_context"),
                    "type": "gather",
                    "content_key": gather_cfg["content_key"],
                    "doc_id_key": gather_cfg["doc_id_key"],
                    "order_key": gather_cfg["order_key"],
                    "peripheral_chunks": gather_cfg.get("peripheral_chunks", {}),
                },
                {
                    "name": map_cfg.get("name", "process_chunk"),
                    "type": "map",
                    "prompt": map_cfg["prompt"],
                    "output": {"schema": map_cfg["output_schema"]},
                    "model": map_cfg.get("model", self.model),
                },
                {
                    "name": reduce_cfg.get("name", "merge_results"),
                    "type": "reduce",
                    "reduce_key": reduce_cfg["reduce_key"],
                    "prompt": reduce_cfg["prompt"],
                    "output": {"schema": reduce_cfg["output_schema"]},
                    "model": reduce_cfg.get("model", self.model),
                    "pass_through": reduce_cfg.get("pass_through", True),
                },
            ],
            "pipeline": {
                "steps": [
                    {
                        "name": "chunking_pipeline",
                        "input": "input_data",
                        "operations": [
                            split_cfg.get("name", "split_doc"),
                            gather_cfg.get("name", "gather_context"),
                            map_cfg.get("name", "process_chunk"),
                            reduce_cfg.get("name", "merge_results"),
                        ],
                    }
                ],
                "output": {
                    "type": self.config.get("output_type", "json"),
                    "path": self.config.get("output_path", "output/results.json"),
                },
            },
        }

        return yaml.dump(pipeline, default_flow_style=False, sort_keys=False)
