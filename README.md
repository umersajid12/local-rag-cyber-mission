# missionrag: code and data of the final experiment

Code, generated datasets and results of the master's thesis "Vector RAG and
Graph-Based RAG for Cyber-to-Mission Impact Analysis with a Local Language Model:
A Prototype and Controlled Evaluation" (Metropolia University of Applied Sciences),
by Syed Umar Moianudin Sajid.

## What is in this folder

| Path | Content |
|---|---|
| `src/missionrag/` | The Python package: dataset generation, retrieval, local model client, evaluation |
| `scripts/` | Command-line scripts for each stage, plus `verify_results.py` |
| `tests/` | Unit tests (no language model, no Docker needed) |
| `prompts/answer/v001.txt` | The answer prompt used in the final run |
| `config/final/` | The configuration of the final run: datasets, model and retrieval settings |
| `config/datasets/pilot_*.yaml` | The pilot configurations, kept to document that the final seeds were never used in piloting |
| `data/generated/missiongraph-e0dfba4f/` | Clean dataset (seed 9001) |
| `data/generated/missiongraph-0614e8a1/` | Distractor dataset (seed 9101) |
| `data/generated/missiongraph-d5455667/` | Branching dataset (seed 9201, secondary retrieval-only check) |
| `results/raw/` | The 1,200 model answers (`runs.jsonl`) and run manifests |
| `results/evaluated/` | The score of every answer |
| `results/final/` | Retrieval-only results, statistics, tables and figures |
| `results/supplementary/` | Post hoc analyses added after the supervisor's review (tag `thesis-release-v2`): stricter path rescoring, graph-only baseline, matched dense control |
| `REPRODUCE.md` | How to verify the results or redo the whole experiment |

## Releases

- `thesis-release`: the final run as it was before the supervisor's review.
- `thesis-release-v2`: adds `results/supplementary/` and the code that produced it
  (`evaluation/path_rescoring.py`, `retrieval/host_seeded_vector_retriever.py`,
  `scripts/supplementary_analysis.py`, `scripts/supplementary_run_host_seeded.sh`,
  `tests/unit/test_path_rescoring.py`). The files of the final run are unchanged.
  The thesis refers to this tag.

The written experiment plan and the pre-run design check are not included. All
settings that the run used are in `config/final/`, `prompts/` and the run manifests
in `results/`.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[vector,dev]"

# check the results and redo the analysis without the language model (5-10 min)
python scripts/verify_results.py --with-tests
```

`verify_results.py` regenerates the datasets from their seeds, rescores all 1,200
stored answers, reruns the statistics and tables, and compares everything with the
stored results. `REPRODUCE.md` gives every command, including a full rerun with the
local model `qwen3:4b-instruct` served by Ollama 0.34.2.

## License

MIT. See `LICENSE`.
