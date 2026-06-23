"""
SynthCI -- version-controlled synthetic data pipelines for AI fine-tuning.
"""

import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .lockfile import Lockfile, ProvenanceEntry
from .config import SynthConfig
from .generator import DataGenerator
from .judge import JudgeFilter
from .decontamination import DecontaminationScanner, ContaminationResult
from .exporter import export_jsonl

COMMANDS = {
    "run": "Run the pipeline defined in synthci.yaml",
    "init": "Create a template synthci.yaml",
    "status": "Show pipeline status",
    "lock": "Lockfile operations (--verify)",
}

TEMPLATE_CONFIG = """# SynthCI pipeline configuration
# Docs: https://github.com/Hhhpraise/synthci

task: my-fine-tune-task
teacher:
  provider: openai
  model: gpt-5
  temperature: 0.8
  max_tokens: 2048
judge:
  provider: anthropic
  model: claude-opus-4.7
  temperature: 0.2
  max_tokens: 512
target_examples: 5000
oversample_factor: 1.5
decontamination:
  benchmarks:
    - mmlu
    - gsm8k
    - humaneval
  mode: block
  threshold: 0.82
seed: auto
output_dir: data
"""

def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        _print_help()
        return 0
    cmd = argv[0]
    if cmd not in COMMANDS:
        print(f"synthci: unknown command '{cmd}'")
        return 1
    if cmd == "init": return _cmd_init()
    if cmd == "status": return _cmd_status()
    if cmd == "lock": return _cmd_lock(argv[1:])
    if cmd == "run": return _cmd_run(argv[1:])
    return 0

def _cmd_init():
    config_path = Path.cwd() / "synthci.yaml"
    if config_path.exists():
        overwrite = input("synthci.yaml already exists. Overwrite? [y/N] ")
        if overwrite.lower() not in ("y", "yes"):
            print("Aborted.")
            return 0
    config_path.write_text(TEMPLATE_CONFIG)
    print(f"Created {config_path}")
    return 0

def _cmd_status():
    config_path = Path.cwd() / "synthci.yaml"
    lock_path = Path.cwd() / "synthci.lock"
    if not config_path.exists():
        print("No synthci.yaml found. Run 'synthci init' to create one.")
        return 1
    config = SynthConfig.from_yaml(config_path.read_text())
    print(f"Task:         {config.task}")
    print(f"Teacher:      {config.teacher.provider}/{config.teacher.model}")
    print(f"Judge:        {config.judge.provider}/{config.judge.model}")
    print(f"Target:       {config.target_examples:,} examples")
    print(f"Decontam:     {', '.join(config.decontamination.benchmarks)} ({config.decontamination.mode})")
    print(f"Output dir:   {config.output_dir}")
    print(f"Seed:         {config.seed}")
    if lock_path.exists():
        lock = Lockfile.from_file(lock_path)
        print(f"\nLast run:     {lock.metadata.last_run or 'never'}")
        print(f"Locked seed:  {lock.metadata.seed}")
        if lock.runs:
            last = lock.runs[-1]
            print(f"Last dataset: {last.output_file} ({last.total_exported:,} examples)")
            print(f"Last hash:    {last.data_hash[:16]}...")
    else:
        print("\nNo lockfile yet -- run 'synthci run' first.")
    return 0

def _cmd_lock(argv):
    lock_path = Path.cwd() / "synthci.lock"
    config_path = Path.cwd() / "synthci.yaml"
    if "--verify" in argv:
        if not lock_path.exists():
            print("FAIL: No synthci.lock found.")
            return 1
        if not config_path.exists():
            print("FAIL: No synthci.yaml found.")
            return 1
        lock = Lockfile.from_file(lock_path)
        config_hash = _hash_config(config_path.read_text())
        if lock.metadata.config_hash != config_hash:
            print("FAIL: synthci.yaml has changed since last lock.")
            return 1
        print("PASS: Lockfile matches current config.")
        return 0
    print("Usage: synthci lock --verify")
    return 1

def _cmd_run(argv):
    ci_mode = "--ci" in argv
    config_path = Path.cwd() / "synthci.yaml"
    if not config_path.exists():
        print("No synthci.yaml found. Run 'synthci init'.")
        return 1
    config_raw = config_path.read_text()
    config = SynthConfig.from_yaml(config_raw)

    # Seed from lockfile for reproducibility
    lock_path = Path.cwd() / "synthci.lock"
    existing_lock = Lockfile.from_file(lock_path) if lock_path.exists() else Lockfile()
    if existing_lock.runs and existing_lock.metadata.seed:
        seed = existing_lock.metadata.seed
        print(f"Seed: {seed} (from lockfile)")
    else:
        seed = config.resolve_seed()
        print(f"Seed: {seed} (auto-generated)")

    # Cross-family judge enforcement
    if config.teacher.provider == config.judge.provider:
        print("ERROR: Teacher and judge must use different model families.")
        print(f"  Teacher: {config.teacher.provider}/{config.teacher.model}")
        print(f"  Judge:   {config.judge.provider}/{config.judge.model}")
        return 1

    # Generate
    generator = DataGenerator(config.teacher, seed=seed)
    target_generated = int(config.target_examples * config.oversample_factor)
    print(f"Generating {target_generated:,} examples (oversampling {config.oversample_factor}x)...")
    examples = generator.generate(config.task, config.prompt_template, target_generated)
    print(f"  Generated: {len(examples):,} examples")

    # Judge filter
    judge = JudgeFilter(config.judge)
    print(f"Judge filtering ({config.judge.provider}/{config.judge.model})...")
    passed, rejected = judge.filter(examples, config.quality_criteria)
    acceptance = len(passed) / len(examples) * 100 if examples else 0
    print(f"  Passed: {len(passed):,} ({acceptance:.1f}%)")
    print(f"  Rejected: {len(rejected):,}")
    if len(passed) < config.target_examples:
        print(f"  Shortfall: {len(passed):,} < {config.target_examples:,} target")

    # Decontamination
    scanner = DecontaminationScanner(config.decontamination.benchmarks, config.decontamination.threshold)
    print(f"Decontamination scan ({', '.join(config.decontamination.benchmarks)})...")
    clean, contaminated = scanner.scan(passed)
    print(f"  Clean: {len(clean):,}")
    print(f"  Contaminated: {len(contaminated):,} (blocked)")
    if contaminated:
        for c in contaminated[:5]:
            print(f"    - {c.reason}")
        if len(contaminated) > 5:
            print(f"    ... and {len(contaminated) - 5} more")

    if config.decontamination.mode == "block":
        final = clean
    else:
        final = passed

    # Export
    output_path = Path.cwd() / config.output_dir
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / f"{config.task}-train.jsonl"
    export_jsonl(final, output_file)
    data_hash = _hash_file(output_file)
    print(f"Export: {output_file} ({len(final):,} examples)")
    print(f"  Provenance: sha256:{data_hash[:16]}...")

    # Lockfile
    run_entry = ProvenanceEntry(
        run_id=str(uuid.uuid4())[:8],
        timestamp=datetime.now(timezone.utc).isoformat(),
        seed=seed, config_hash=_hash_config(config_raw),
        teacher_model=f"{config.teacher.provider}/{config.teacher.model}",
        judge_model=f"{config.judge.provider}/{config.judge.model}",
        total_generated=len(examples), total_passed_judge=len(passed),
        total_contaminated=len(contaminated), total_exported=len(final),
        output_file=str(output_file.relative_to(Path.cwd())),
        data_hash=data_hash,
        decontamination_results=[
            {"benchmark": c.benchmark, "count": c.count, "max_similarity": c.max_similarity}
            for c in contaminated[:20]
        ] if contaminated else [],
    )
    existing_lock.metadata.config_hash = _hash_config(config_raw)
    existing_lock.metadata.seed = seed
    existing_lock.metadata.last_run = run_entry.timestamp
    existing_lock.runs.append(run_entry)
    existing_lock.to_file(lock_path)
    print(f"Lockfile: synthci.lock (run {run_entry.run_id})")

    # CI exit
    if ci_mode:
        if config.decontamination.mode == "warn" and contaminated:
            print(f"\nCI FAIL: {len(contaminated)} contaminated examples in warn mode.")
            return 1
        elif contaminated:
            print(f"\nCI note: {len(contaminated)} contaminated examples were blocked. Export is clean.")
        else:
            print("\nCI PASS: No contamination detected.")

    print(f"\nPipeline complete. {len(final):,} clean examples ready for fine-tuning.")
    return 0

def _hash_config(raw):
    return hashlib.sha256(raw.encode()).hexdigest()

def _hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def _print_help():
    print("SynthCI -- version-controlled synthetic data pipelines for AI fine-tuning\n")
    print("Usage: synthci <command> [options]\n")
    print("Commands:")
    for name, desc in COMMANDS.items():
        print(f"  {name:<12} {desc}")
    print("\nOptions:")
    print("  --ci        Run in CI mode (fails non-zero on contamination)")
    print("  --verify    Verify lockfile matches current config")
    print("\nVersion: synthci v0.1.3")

if __name__ == "__main__":
    raise SystemExit(main())
