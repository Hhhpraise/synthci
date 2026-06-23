"""Lockfile management — reproducible artifact tracking for SynthCI pipelines."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class ProvenanceEntry:
    """A single pipeline run recorded in the lockfile."""
    run_id: str
    timestamp: str
    seed: int
    config_hash: str
    teacher_model: str
    judge_model: str
    total_generated: int
    total_passed_judge: int
    total_contaminated: int
    total_exported: int
    output_file: str
    data_hash: str
    decontamination_results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "seed": self.seed,
            "config_hash": self.config_hash,
            "teacher_model": self.teacher_model,
            "judge_model": self.judge_model,
            "total_generated": self.total_generated,
            "total_passed_judge": self.total_passed_judge,
            "total_contaminated": self.total_contaminated,
            "total_exported": self.total_exported,
            "output_file": self.output_file,
            "data_hash": self.data_hash,
            "decontamination_results": self.decontamination_results,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ProvenanceEntry":
        return cls(
            run_id=d["run_id"],
            timestamp=d["timestamp"],
            seed=d["seed"],
            config_hash=d["config_hash"],
            teacher_model=d["teacher_model"],
            judge_model=d["judge_model"],
            total_generated=d["total_generated"],
            total_passed_judge=d["total_passed_judge"],
            total_contaminated=d["total_contaminated"],
            total_exported=d["total_exported"],
            output_file=d["output_file"],
            data_hash=d["data_hash"],
            decontamination_results=d.get("decontamination_results", []),
        )


@dataclass
class LockMetadata:
    config_hash: str = ""
    seed: int = 0
    last_run: str = ""

    def to_dict(self) -> dict:
        return {
            "config_hash": self.config_hash,
            "seed": self.seed,
            "last_run": self.last_run,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LockMetadata":
        return cls(
            config_hash=d.get("config_hash", ""),
            seed=d.get("seed", 0),
            last_run=d.get("last_run", ""),
        )


@dataclass
class Lockfile:
    """Represents synthci.lock — the reproducibility anchor."""
    metadata: LockMetadata = field(default_factory=LockMetadata)
    runs: list[ProvenanceEntry] = field(default_factory=list)
    version: str = "1"

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "metadata": self.metadata.to_dict(),
            "runs": [r.to_dict() for r in self.runs],
        }

    def to_file(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_dict(cls, d: dict) -> "Lockfile":
        return cls(
            version=d.get("version", "1"),
            metadata=LockMetadata.from_dict(d.get("metadata", {})),
            runs=[ProvenanceEntry.from_dict(r) for r in d.get("runs", [])],
        )

    @classmethod
    def from_file(cls, path: Path) -> "Lockfile":
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text()))
