# Assistant

An offline personal assistant for Linux laptops, built around a small local LLM. The model only
proposes tool calls; plain code verifies and executes them.

Status: Phase 10 (content search). The assistant works from a request to an answer with a local Ollama
model and finds files by name and by the text in them; `run_eval` measures it with `--content on|off`.
See [AGENTS.md](AGENTS.md) for the full design, contracts and configuration variables.

## Commands

```bash
pip install -e ".[dev]"
pytest -q
ruff check .
python eval/validate_data.py
python eval/run_eval.py --stage tool_recall
python eval/run_eval.py --stage file_recall
python eval/run_eval.py --stage e2e --mode retrieved     # or --mode all_tools
python -m assistant "find my notes file"
```
