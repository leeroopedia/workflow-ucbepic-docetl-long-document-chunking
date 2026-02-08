#!/usr/bin/env python3
"""
Run the long document chunking pipeline.

Executes the local stages (assess, split, gather) and optionally
generates a DocETL YAML config for the full LLM-powered pipeline.

Usage:
    python scripts/run_pipeline.py --config config/pipeline_config.yaml
    python scripts/run_pipeline.py --config config/pipeline_config.yaml --generate-yaml
    python scripts/run_pipeline.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipelines.chunking_pipeline import ChunkingPipeline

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
        "--config",
        type=str,
        default="config/pipeline_config.yaml",
        help="Path to the pipeline configuration YAML file.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to input data file. Overrides the config file setting.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save enriched chunks. Defaults to output/chunks.json.",
    )
    parser.add_argument(
        "--generate-yaml",
        action="store_true",
        help="Generate a DocETL YAML pipeline config and print to stdout.",
    )
    parser.add_argument(
        "--save-yaml",
        type=str,
        default=None,
        help="Save the generated DocETL YAML config to this file path.",
    )
    parser.add_argument(
        "--assess-only",
        action="store_true",
        help="Only assess document lengths without running the pipeline.",
    )
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Config file not found: %s", args.config)
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    pipeline = ChunkingPipeline(config)

    # Determine data path
    data_path = args.data or config.get("input_path", "examples/sample_data.json")

    if args.generate_yaml or args.save_yaml:
        yaml_output = pipeline.generate_yaml()
        if args.save_yaml:
            Path(args.save_yaml).parent.mkdir(parents=True, exist_ok=True)
            with open(args.save_yaml, "w", encoding="utf-8") as f:
                f.write(yaml_output)
            logger.info("YAML config saved to %s", args.save_yaml)
        else:
            print(yaml_output)
        return

    if not Path(data_path).exists():
        logger.error(
            "Data file not found: %s. "
            "Create sample data with: python scripts/generate_sample_data.py",
            data_path,
        )
        sys.exit(1)

    if args.assess_only:
        documents = pipeline.load_data(data_path)
        stats = pipeline.assess(documents)
        print(json.dumps(stats, indent=2))
        return

    # Run local stages
    enriched_chunks = pipeline.run_local(data_path)

    # Save output
    output_path = args.output or "output/chunks.json"
    pipeline.save_chunks(enriched_chunks, output_path)

    logger.info(
        "Pipeline complete. %d enriched chunks saved to %s.",
        len(enriched_chunks),
        output_path,
    )
    logger.info(
        "To run the full LLM-powered pipeline, generate a YAML config with "
        "--generate-yaml and use 'docetl run <config.yaml>'."
    )


if __name__ == "__main__":
    main()
