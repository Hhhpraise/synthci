# Contributing to SynthCI

Thanks for your interest in contributing. SynthCI is a Python CLI tool for version-controlled, reproducible synthetic data pipelines.

## Contribution Process

1. **Fork** the repository
2. **Create a feature branch**: `git checkout -b feature/your-feature-name`
3. **Install in development mode**: `pip install -e ".[dev]"`
4. **Make your changes** and test: `synthci run` with the built-in task templates
5. **Submit a PR** with a clear description of what you changed and why

## Areas to Contribute

### API Provider Integration
The current v0.1 uses built-in task templates (no API keys needed). The production path is to integrate real API calls:

- **OpenAI**: `openai` Python SDK for teacher/judge calls
- **Anthropic**: `anthropic` Python SDK for cross-family judging
- **Ollama**: Local model support via Ollama REST API
- **LM Studio**: OpenAI-compatible local endpoint

The generator (`synthci/generator.py`) and judge (`synthci/judge.py`) have clear extension points. Search for `# Production:` comments to find the integration points.

### Decontamination Scanner Improvements
Currently uses hash-based simulation. Production improvements:

- **Embedding-based similarity**: Integrate `sentence-transformers` for benchmark corpus embedding comparison
- **n-gram Bloom filter**: Implement Bloom filter pre-screening for lexical overlap
- **Reasoning-pattern matching**: Integrate CANARY-style hidden-state detection
- **Additional benchmarks**: Add support for ARC, HellaSwag, TruthfulQA contamination scanning

### CI/CD Templates
Contribute GitHub Actions workflow templates:

- `.github/workflows/synthci-verify.yml`: Run `synthci lock --verify` on PRs
- `.github/workflows/synthci-generate.yml`: Run full `synthci run --ci` on schedule
- Pre-commit hook: `synthci lock --verify` as a git pre-commit hook

### Task Template Contributions
Add more built-in task templates to `synthci/generator.py` `DEMO_TASKS`. Each template needs 5+ high-quality instruction-response pairs. Current templates: `qa-bot-fine-tune`, `customer-support`, `code-review`.

## Development Setup

```bash
git clone https://github.com/Hhhpraise/synthci.git
cd synthci
pip install -e .
synthci init
# Edit synthci.yaml: change task to "qa-bot-fine-tune"
synthci run
```

## Code Guidelines

- Python 3.10+ with type hints
- Follow PEP 8, 4-space indentation
- Use `pathlib.Path` for all file operations
- New modules should be importable as `synthci.newmodule`
- CLI changes should follow the existing command structure

## Questions?

Open an issue on GitHub.
