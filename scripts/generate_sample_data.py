#!/usr/bin/env python3
"""
Generate sample data for testing the long document chunking pipeline.

Creates a JSON file with synthetic long documents that can be used
to verify the split-gather pipeline works correctly.

Usage:
    python scripts/generate_sample_data.py
    python scripts/generate_sample_data.py --output examples/sample_data.json --num-docs 3
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SAMPLE_SECTIONS = [
    {
        "title": "Introduction",
        "content": (
            "This document provides an analysis of emerging trends in renewable energy "
            "policy across multiple jurisdictions. The global transition to clean energy "
            "sources has accelerated significantly in recent years, driven by concerns "
            "about climate change, energy security, and economic opportunity. This report "
            "examines the policy frameworks, implementation challenges, and outcomes "
            "observed across different regions."
        ),
    },
    {
        "title": "Background and Context",
        "content": (
            "The Paris Agreement of 2015 established a global framework for addressing "
            "climate change, with nearly all nations committing to reduce greenhouse gas "
            "emissions. Since then, renewable energy has become increasingly cost-competitive "
            "with fossil fuels. Solar photovoltaic costs have declined by over 85% since "
            "2010, while wind energy costs have fallen by approximately 55%. These cost "
            "reductions have fundamentally altered the economic calculus of energy policy, "
            "making renewable energy not just an environmental imperative but an economic "
            "opportunity. Government policies have played a crucial role in this transition "
            "through subsidies, tax incentives, renewable portfolio standards, feed-in "
            "tariffs, and carbon pricing mechanisms."
        ),
    },
    {
        "title": "Policy Framework Analysis",
        "content": (
            "We examined renewable energy policies across 50 jurisdictions, categorizing "
            "them into several key areas: (1) Direct financial incentives including tax "
            "credits, rebates, and grants; (2) Market-based mechanisms such as renewable "
            "energy certificates and carbon trading systems; (3) Regulatory mandates "
            "including renewable portfolio standards and building codes; (4) Research and "
            "development funding for emerging technologies; and (5) Grid infrastructure "
            "investments to support distributed generation. Each category presents unique "
            "advantages and challenges depending on the jurisdiction's economic conditions, "
            "existing energy infrastructure, and political context. Our analysis reveals "
            "that the most successful approaches typically combine multiple policy instruments "
            "in a complementary fashion rather than relying on a single mechanism."
        ),
    },
    {
        "title": "Implementation Challenges",
        "content": (
            "Despite significant progress, several challenges continue to impede the "
            "transition to renewable energy. Grid integration remains a primary concern, "
            "as the variable nature of solar and wind generation creates balancing "
            "challenges for system operators. Energy storage solutions, while improving "
            "rapidly, have not yet reached the scale and cost levels needed for widespread "
            "deployment. Permitting and siting processes for renewable energy projects "
            "often face local opposition and regulatory delays. Workforce development "
            "is another critical challenge, as the transition requires retraining workers "
            "from fossil fuel industries and developing new skill sets in communities "
            "affected by the energy transition. Additionally, supply chain constraints "
            "for critical minerals used in batteries and solar panels pose risks to the "
            "pace of deployment."
        ),
    },
    {
        "title": "Regional Outcomes",
        "content": (
            "Our analysis of regional outcomes reveals significant variation in the "
            "effectiveness of different policy approaches. European nations with strong "
            "feed-in tariff programs saw early rapid adoption but have since shifted "
            "toward auction-based systems that have driven further cost reductions. "
            "The United States has relied heavily on federal tax credits combined with "
            "state-level renewable portfolio standards, resulting in substantial growth "
            "but with significant interstate variation. China has combined massive "
            "industrial policy support with domestic deployment mandates, becoming both "
            "the world's largest producer and consumer of renewable energy equipment. "
            "Developing nations have increasingly adopted mini-grid and distributed "
            "generation approaches to extend energy access while leapfrogging traditional "
            "centralized infrastructure."
        ),
    },
    {
        "title": "Conclusions and Recommendations",
        "content": (
            "Based on our comprehensive analysis, we recommend the following policy "
            "priorities for jurisdictions seeking to accelerate their clean energy "
            "transition: First, adopt technology-neutral clean energy standards that "
            "allow market competition to determine the optimal generation mix. Second, "
            "invest in grid modernization and energy storage to address integration "
            "challenges. Third, streamline permitting processes while maintaining "
            "environmental protections. Fourth, establish robust workforce development "
            "programs to ensure a just transition for affected communities. Fifth, "
            "participate in international cooperation frameworks to address supply chain "
            "vulnerabilities and share best practices. The evidence clearly demonstrates "
            "that a well-designed policy framework can achieve both environmental and "
            "economic objectives simultaneously."
        ),
    },
]


def generate_long_document(num_repetitions: int = 8) -> str:
    """Generate a synthetic long document by repeating sections.

    Args:
        num_repetitions: How many times to repeat the section set
            to create a longer document.

    Returns:
        A long text string simulating a real document.
    """
    parts = []
    for rep in range(num_repetitions):
        for section in SAMPLE_SECTIONS:
            if rep == 0:
                parts.append(f"\n## {section['title']}\n\n{section['content']}")
            else:
                parts.append(
                    f"\n## {section['title']} (Continued — Part {rep + 1})"
                    f"\n\n{section['content']}"
                )
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=str,
        default="examples/sample_data.json",
        help="Output path for the generated sample data.",
    )
    parser.add_argument(
        "--num-docs",
        type=int,
        default=2,
        help="Number of sample documents to generate.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=8,
        help="Number of section repetitions per document (controls length).",
    )
    args = parser.parse_args()

    documents = []
    for i in range(args.num_docs):
        doc = {
            "id": f"doc_{i + 1}",
            "title": f"Renewable Energy Policy Analysis — Report {i + 1}",
            "extracted_text": generate_long_document(args.repetitions),
        }
        documents.append(doc)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)

    logger.info("Generated %d sample documents at %s.", len(documents), args.output)


if __name__ == "__main__":
    main()
