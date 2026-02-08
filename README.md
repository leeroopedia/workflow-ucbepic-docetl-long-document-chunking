# Long Document Chunking with DocETL

> Split-gather-map-reduce pipeline for processing documents that exceed LLM context windows using [DocETL](https://github.com/ucbepic/docetl).

## Overview

### What is this?

A ready-to-use pipeline that breaks long documents into manageable chunks, enriches each chunk with surrounding context, processes them independently with an LLM, and merges the results back into a single document-level output. This implements the "split-gather-map-reduce" pattern — a core DocETL idiom for long document analysis.

### Why use this?

LLMs have context window limits. Even when a document technically fits, very long inputs often produce low-quality results due to attention dilution. This pipeline solves both problems by splitting documents into focused chunks while preserving enough surrounding context for accurate analysis.

Without this workflow, you would need to manually break documents apart, keep track of which pieces belong together, and figure out how to merge the results — a tedious and error-prone process.

### When to use this?

Use this pipeline when:

- Documents exceed the LLM's context window (typically 128K tokens for current models)
- Long documents produce degraded output quality even when they fit in context
- You need to process large collections of lengthy documents systematically

**Example use cases:**
- Analyzing lengthy legal filings (motions, briefs, court transcripts)
- Extracting information from research papers and technical reports
- Processing long-form interview transcripts or meeting recordings
- Summarizing concatenated product reviews spanning hundreds of pages

---

## Quick Start

### Prerequisites

- Python 3.10+
- [DocETL](https://github.com/ucbepic/docetl) (optional, for running the full LLM-powered pipeline)
- An OpenAI API key or other LiteLLM-compatible provider key (for LLM steps)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ucbepic-docetl-long-document-chunking.git
cd workflow-ucbepic-docetl-long-document-chunking
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Generate sample data to test with
python scripts/generate_sample_data.py

# 2. Assess whether your documents need chunking
python scripts/assess_documents.py --data examples/sample_data.json --key extracted_text

# 3. Run the local pipeline stages (split + gather)
python scripts/run_pipeline.py --config config/pipeline_config.yaml --data examples/sample_data.json

# 4. Generate a DocETL YAML config for the full LLM-powered pipeline
python scripts/run_pipeline.py --config config/pipeline_config.yaml --generate-yaml
```

---

## Project Structure

```
workflow-ucbepic-docetl-long-document-chunking/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── pipeline_config.yaml        # Pipeline configuration (chunk size, prompts, etc.)
├── src/
│   ├── __init__.py
│   ├── operations/
│   │   ├── __init__.py
│   │   ├── split.py                # Split operation (token_count / delimiter)
│   │   └── gather.py               # Gather peripheral context operation
│   └── utils/
│       ├── __init__.py
│       └── token_counter.py        # Token counting and chunk size estimation
├── pipelines/
│   ├── __init__.py
│   └── chunking_pipeline.py        # Pipeline orchestration (assess → split → gather)
├── scripts/
│   ├── run_pipeline.py             # Main entry point
│   ├── assess_documents.py         # Document length assessment tool
│   └── generate_sample_data.py     # Generate test data
└── examples/
    └── .gitkeep                    # Sample data directory
```

**Why this structure?** This is a data processing pipeline, so the code is organized by responsibility: `src/operations/` contains the core chunking operations (split and gather), `src/utils/` has supporting utilities, `pipelines/` handles orchestration, and `scripts/` provides user-facing entry points. Configuration is separated into `config/` to make it easy to swap parameters without touching code.

---

## Configuration

All pipeline parameters are controlled through `config/pipeline_config.yaml`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | LLM model name (used for tokenizer and LLM calls) | `gpt-4o` |
| `context_limit` | Target LLM context window in tokens | `128000` |
| `split.split_key` | Document field containing text to split | `extracted_text` |
| `split.method` | Splitting method: `token_count` or `delimiter` | `token_count` |
| `split.method_kwargs.num_tokens` | Tokens per chunk (for `token_count` method) | `4000` |
| `gather.peripheral_chunks` | How much adjacent context to include | 1 prev + 1 next |
| `map.prompt` | Jinja2 template for chunk-level LLM processing | *(see config)* |
| `map.output_schema` | Expected output fields from the map step | `themes`, `findings` |
| `reduce.reduce_key` | Field to group chunks by (document ID) | `split_doc_id` |
| `reduce.prompt` | Jinja2 template for merging chunk results | *(see config)* |

### Choosing a Chunk Size

- **Small chunks (1,000–4,000 tokens):** More chunks per document, finer-grained analysis, higher LLM cost
- **Large chunks (10,000–50,000 tokens):** Fewer chunks, broader context per chunk, lower cost
- Use `python scripts/assess_documents.py` to get recommendations based on your data

### Splitting Methods

- **`token_count`**: Fixed-size chunks. Best for uniform analysis across all parts of a document.
- **`delimiter`**: Split on a string pattern (e.g., `"\n\n"` for paragraphs, `"---"` for sections). Best when documents have natural section boundaries.

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Assess Document Length

```bash
python scripts/assess_documents.py \
    --data your_data.json \
    --key text_field \
    --context-limit 128000
```

This reports token statistics and recommends whether chunking is needed.

#### 2. Configure the Pipeline

Edit `config/pipeline_config.yaml`:
- Set `split.split_key` to match your document's text field
- Choose `split.method` and adjust `method_kwargs`
- Customize the `map.prompt` for your analysis task
- Customize the `reduce.prompt` for how results should be merged

#### 3. Run Local Stages

```bash
python scripts/run_pipeline.py \
    --config config/pipeline_config.yaml \
    --data your_data.json \
    --output output/chunks.json
```

This runs split and gather locally, producing enriched chunks ready for LLM processing.

#### 4. Run the Full Pipeline with DocETL

Generate a YAML config and run it with the DocETL CLI:

```bash
# Generate the YAML
python scripts/run_pipeline.py \
    --config config/pipeline_config.yaml \
    --save-yaml output/docetl_pipeline.yaml

# Install DocETL and run
pip install docetl
export OPENAI_API_KEY="your-key-here"
docetl run output/docetl_pipeline.yaml
```

### Advanced Options

```bash
# Assess only — skip pipeline execution
python scripts/run_pipeline.py --config config/pipeline_config.yaml --assess-only

# Generate sample data with custom parameters
python scripts/generate_sample_data.py --num-docs 5 --repetitions 12

# Print YAML to stdout for inspection
python scripts/run_pipeline.py --config config/pipeline_config.yaml --generate-yaml
```

---

## How It Works

The pipeline follows the split-gather-map-reduce pattern:

```
┌─────────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│   Assess    │ ──▶ │  Split   │ ──▶ │  Gather  │ ──▶ │   Map    │ ──▶ │  Reduce  │
│  Doc Length  │     │ into     │     │ Context  │     │  (LLM)   │     │  (LLM)   │
│             │     │ Chunks   │     │          │     │          │     │          │
└─────────────┘     └──────────┘     └──────────┘     └──────────┘     └──────────┘
                         │                │                │                │
                    Token-based      Add previous/     Process each    Merge chunk
                    or delimiter     next chunk         chunk with      results by
                    splitting        context            the LLM         document ID
```

1. **Assess**: Count tokens to determine if chunking is needed.
2. **Split**: Divide each document into chunks by token count or delimiter.
3. **Gather**: Enrich each chunk with context from adjacent chunks and headers.
4. **Map**: Process each chunk independently with an LLM (extracts themes, findings, etc.).
5. **Reduce**: Merge all chunk-level results for the same document into a unified output.

---

## References

- [DocETL Repository](https://github.com/ucbepic/docetl)
- [Split and Gather Tutorial](https://ucbepic.github.io/docetl/examples/split-gather)
- [Split Operation Reference](https://ucbepic.github.io/docetl/operators/split)
- [Gather Operation Reference](https://ucbepic.github.io/docetl/operators/gather)

---

## License

MIT
