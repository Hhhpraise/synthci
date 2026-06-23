"""JSONL exporter — writes training examples in standard fine-tuning formats."""

import json
from pathlib import Path

from .generator import GeneratorExample


def export_jsonl(examples: list[GeneratorExample], path: Path) -> None:
    """Export examples as JSONL in ShareGPT/Alpaca-compatible format.

    Each line: {"messages": [{"role": "user", "content": instruction},
                             {"role": "assistant", "content": response}]}
    """
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            record = {
                "messages": [
                    {"role": "user", "content": ex.instruction},
                    {"role": "assistant", "content": ex.response},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
