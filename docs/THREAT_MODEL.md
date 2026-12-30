# Threat Model — `BioEvidence-LLM-4bit-QLoRA`

> **Status:** Draft created during defensive source audit using [`cloudflare/security-audit-skill`](https://github.com/cloudflare/security-audit-skill).

## Deployment Assumptions
- Local-first biomedical research and educational studio (NOT for clinical diagnosis or treatment).
- Gradio UI (`app/app.py`) should remain bound to `127.0.0.1` unless placed behind authentication and TLS.

## Trust Boundaries & Controls
1. **Hugging Face Write Token Handling (`app/app.py`)**
   - *Invariant:* `HF_TOKEN` must never be serialized into the Gradio frontend config JSON or passed via subprocess `--token` CLI arguments.
   - *Control:* `token_input` defaults to `""`; server reads `os.getenv("HF_TOKEN")` only when blank, and passes `HF_TOKEN` via subprocess `env`.
2. **Model Loading Supply Chain (`configs/model.yaml`, `generator.py`, `train.py`)**
   - *Invariant:* Remote custom code execution (`trust_remote_code`) must default to `False`.
   - *Control:* Disabled across `configs/model.yaml`, `BioEvidenceGenerator`, and `train.py`.
3. **External Literature Ingestion (`src/data/pmc_loader.py`)**
   - *Invariant:* PMCID values cannot escape `data/raw/pmc/` or inject path segments into NCBI BioC URLs.
   - *Control:* Strict `re.fullmatch(r"PMC\d+", clean_pmcid)` plus `.resolve().is_relative_to(self.raw_dir.resolve())`.
4. **Evaluation Integrity (`src/evaluation/evaluator.py`, `src/preprocessing/leakage.py`)**
   - *Invariant:* Empty evidence cannot score 100% grounded; unmeasured splits must not emit fabricated target metrics; multi-Q&A records from the same document group together during train/eval splitting.
