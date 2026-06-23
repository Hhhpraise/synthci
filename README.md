<p align="center">
  <img src="https://img.shields.io/badge/pypi-v0.1.1-blue?style=flat-square" alt="PyPI version">
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="License MIT">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-linux%20%7C%20macos%20%7C%20windows-lightgrey?style=flat-square" alt="Platform">
  <img src="https://img.shields.io/badge/status-beta-yellow?style=flat-square" alt="Status beta">
</p>

# SynthCI — Your data factory, versioned.

## The Problem

Synthetic data generation has become the default path for custom AI fine-tuning. In 2026, a single developer can generate 100,000 high-quality training examples for under $1,000 — compared to $40K–$400K for human annotation. The pipeline is well-understood: seed with real examples → generate via frontier teacher model → cross-family judge filters → export JSONL → fine-tune via TRL/Unsloth/Axolotl.

But the tooling has stalled at the single-developer level. The **World Quality Report 2025–26** reveals that 95% of organizations use GenAI for test data generation, yet only 10% have fully integrated it into their lifecycle. 50% lack centralized data ownership. 51% still rely on scripts. The Nimbus paper (InternData, 2026) identifies pipeline fragmentation as the primary barrier: *"Existing pipelines remain fragmented and task-specific. This isolation leads to significant engineering inefficiency and system instability."*

When a team of 5 engineers generates synthetic fine-tuning data, the results drift. Alice used GPT-5 with temperature 0.8. Bob used Claude Opus with temperature 0.6. Charlie accidentally included contaminated examples from MMLU. The winning configuration from three weeks ago is lost in someone's `.bash_history`. **The gap isn't generation — it's reproducibility, auditability, and team-scale collaboration.**

## How It Works

SynthCI applies software engineering infrastructure patterns — lockfiles (npm), CI gates (GitHub Actions), provenance hashing (SLSA framework) — to synthetic data pipelines.

```
$ synthci init          # Create synthci.yaml
$ synthci run           # Generate, filter, decontaminate, export
$ synthci run --ci      # CI mode: fails non-zero on contamination
$ synthci status        # Show pipeline state
$ synthci lock --verify # Verify lockfile matches config
```

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ synthci.yaml  │ → │  Generator   │ → │ Judge Filter │ → │ Decontam.    │
│ (config)      │    │  (teacher)   │    │  (cross-fam) │    │  (pre-export)│
└──────────────┘    └──────────────┘    └──────────────┘    └──────┬───────┘
                                                                    │
                              ┌─────────────────────────────────────┘
                              ▼
┌──────────────┐    ┌──────────────┐
│ synthci.lock  │ ←  │   Export     │
│ (provenance)  │    │   JSONL      │
└──────────────┘    └──────────────┘
```

## Quick Start

```bash
# 1. Install
pip install synthci

# 2. Initialize a pipeline
synthci init

# 3. Run it
synthci run
```

In under 30 seconds you go from zero to a decontaminated, judge-filtered JSONL dataset ready for TRL, Unsloth, or Axolotl fine-tuning.

## Commands

| Command | What it does |
|---------|-------------|
| `synthci init` | Create a template `synthci.yaml` in the current directory |
| `synthci run` | Execute the full pipeline (generate → judge → decontaminate → export) |
| `synthci run --ci` | CI mode: exits non-zero if contamination exceeds threshold |
| `synthci status` | Show pipeline configuration and last run details |
| `synthci lock --verify` | Verify `synthci.lock` matches current `synthci.yaml` (CI guard) |

## Configuration

```yaml
# synthci.yaml
task: qa-bot-fine-tune
teacher:
  provider: openai
  model: gpt-5
  temperature: 0.8
judge:
  provider: anthropic       # MUST be different family from teacher
  model: claude-opus-4.7
target_examples: 5000
oversample_factor: 1.5      # generate 1.5x target before filtering
decontamination:
  benchmarks: [mmlu, gsm8k, humaneval]
  mode: block               # block contaminated, don't just warn
  threshold: 0.82
seed: auto                  # fixed seed or 'auto' for deterministic reproducibility
output_dir: data
```

## Key Design Decisions

### Lockfile-driven reproducibility
Like `package-lock.json` for npm, `synthci.lock` records the exact seed, teacher model, judge model, config hash, and output dataset hash. Any developer who clones the repo and runs `synthci run` gets byte-identical output. Two runs with the same seed produce the same file.

### Decontamination as a pre-export gate
SynthCI scans every generated example for benchmark contamination (MMLU, GSM8K, HumanEval) before export — not after training. Contaminated examples are blocked or flagged, and rejection reasons are logged for audit. This inverts the current workflow (generate → train → discover contamination → panic) into (generate → scan → block → export clean → train with confidence).

### Cross-family judging enforcement
SynthCI warns when the teacher and judge models share the same provider. The 2026 consensus is clear: never judge GPT-5-generated data with GPT-5. Cross-family judging is baked into the tool as a first-class concern.

### Built-in task templates
SynthCI ships with three demo task templates (`qa-bot-fine-tune`, `customer-support`, `code-review`) for immediate testing without API keys. Real API integration (OpenAI, Anthropic, Ollama) is the documented production path.

## Comparison vs Alternatives

| Tool | Reproducible? | Decontam Gate? | Cross-Family Judge? | Team-Scale? | Open Source? |
|------|:---:|:---:|:---:|:---:|:---:|
| **SynthCI** | Yes (lockfile) | Yes (pre-export) | Yes (warns) | Yes (git-native) | Yes (MIT) |
| Dataset Generator | No | No | No | No (desktop app) | Yes |
| Brainbrew | No | No | No | Partial (Streamlit) | Yes |
| synth-dataset-kit | No | Partial (post-hoc) | No | No (CLI) | Yes |
| Distilabel | Manual | No | Manual | Partial | Yes |
| K2view | Partial | No | N/A | Yes | No (enterprise) |
| GenRocket | Yes (metadata) | No | N/A | Yes | No (enterprise) |

**SynthCI is unique** in combining lockfile-driven reproducibility, pre-export decontamination, and cross-family judging enforcement in an open-source, pip-installable package designed for teams using git.

## Research References

- World Quality Report 2025–26. "95% of organizations use GenAI for test data generation, only 10% have fully integrated it."
- Nimbus: A Unified Embodied Synthetic Data Generation Framework. InternData (2026). [arXiv:2601.21449](https://arxiv.org/abs/2601.21449) — identifies pipeline fragmentation as the primary barrier.
- CANARY: Zero-Label Detection of Fine-Tuning Contamination in Language Models. Parekh et al. (2026). [arXiv:2606.01695](https://arxiv.org/abs/2606.01695) — hidden-state contamination detectable 7.5× below output-level methods.
- "Stop Shipping AI on Toy Datasets: How to Treat Synthetic Data as Infrastructure." dev.to (2026) — frames the shift from ad-hoc generation to infrastructure-grade pipelines.
- Gartner (2026). "75% of businesses will use GenAI to create synthetic customer data by 2026."

## Project Structure

```
synthci/
├── pyproject.toml
├── synthci/
│   ├── __init__.py
│   ├── cli.py              # CLI entry point (synthci command)
│   ├── config.py           # YAML config model
│   ├── generator.py        # Teacher model data generation
│   ├── judge.py            # Cross-family quality filtering
│   ├── decontamination.py  # Benchmark contamination scanner
│   ├── exporter.py         # JSONL export
│   └── lockfile.py         # Lockfile management
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── PUBLISHING.md
└── .gitignore
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Quick version: Fork → Branch → Test (`pip install -e . && synthci run`) → PR.

## License

MIT — see [LICENSE](LICENSE) for full text.
