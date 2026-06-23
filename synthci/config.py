"""Configuration model for SynthCI pipelines."""

from __future__ import annotations

import hashlib
import random
import uuid
from dataclasses import dataclass, field
from typing import Any

import yaml


@dataclass
class ModelConfig:
    provider: str  # openai | anthropic | ollama | lmstudio | openai-compat
    model: str
    temperature: float = 0.8
    max_tokens: int = 2048

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        return cls(
            provider=d.get("provider", "openai"),
            model=d.get("model", "gpt-5"),
            temperature=float(d.get("temperature", 0.8)),
            max_tokens=int(d.get("max_tokens", 2048)),
        )


@dataclass
class DecontaminationConfig:
    benchmarks: list[str] = field(default_factory=lambda: ["mmlu", "gsm8k", "humaneval"])
    mode: str = "block"  # block | warn
    threshold: float = 0.82

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DecontaminationConfig":
        return cls(
            benchmarks=d.get("benchmarks", ["mmlu", "gsm8k", "humaneval"]),
            mode=d.get("mode", "block"),
            threshold=float(d.get("threshold", 0.82)),
        )


@dataclass
class SynthConfig:
    task: str
    teacher: ModelConfig
    judge: ModelConfig
    target_examples: int = 5000
    oversample_factor: float = 1.5
    decontamination: DecontaminationConfig = field(default_factory=DecontaminationConfig)
    seed: str | int = "auto"
    output_dir: str = "data"
    quality_criteria: str = "Accuracy, relevance, diversity, and instruction-following."
    prompt_template: str | None = None  # None = use built-in template

    def resolve_seed(self) -> int:
        """Resolve 'auto' seed or return the fixed seed as int."""
        if self.seed == "auto":
            return random.randint(0, 2**31 - 1)
        return int(self.seed)

    @classmethod
    def from_yaml(cls, raw: str) -> "SynthConfig":
        data = yaml.safe_load(raw)
        if data is None:
            data = {}

        teacher = ModelConfig.from_dict(data.get("teacher", {}))
        judge = ModelConfig.from_dict(data.get("judge", {}))
        decontam = DecontaminationConfig.from_dict(data.get("decontamination", {}))

        return cls(
            task=data.get("task", "untitled"),
            teacher=teacher,
            judge=judge,
            target_examples=int(data.get("target_examples", 5000)),
            oversample_factor=float(data.get("oversample_factor", 1.5)),
            decontamination=decontam,
            seed=data.get("seed", "auto"),
            output_dir=data.get("output_dir", "data"),
            quality_criteria=data.get("quality_criteria",
                "Accuracy, relevance, diversity, and instruction-following."),
            prompt_template=data.get("prompt_template"),
        )

    @classmethod
    def from_file(cls, path: str) -> "SynthConfig":
        with open(path) as f:
            return cls.from_yaml(f.read())
