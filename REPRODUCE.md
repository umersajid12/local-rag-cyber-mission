# Reproducing and verifying the final experiment

This file lists the commands for two jobs:

- **Part A: verify the existing results and redo the analysis.** This uses the
  stored model answers and does not need the language model. It takes about 5 to
  10 minutes.
- **Part B: redo the whole experiment.** This regenerates the data, rebuilds the
  indexes, asks the local model all 1,200 questions again, and recomputes
  everything. It takes one night on a CPU-only machine.

All commands are run from the repository root in a bash shell. The final run used
Ubuntu 22.04 under Windows Subsystem for Linux (WSL2) and Python 3.10.12.

---

## 0. Setup (both parts)

```bash
python3 -m venv ~/thesis_venv
source ~/thesis_venv/bin/activate
pip install -e ".[vector,dev]"
```

This installs the package and its dependencies, including faiss-cpu,
sentence-transformers and pytest. The embedding model
`sentence-transformers/all-MiniLM-L6-v2` is downloaded on first use.

Part B also needs the local language model:

```bash
# Install Ollama 0.34.2 (https://ollama.com), then:
ollama pull qwen3:4b-instruct
python scripts/check_llm.py --model qwen3:4b-instruct
```

`check_llm.py` prints the Ollama version and the model digest. The final run used
digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`. A
different digest means a different model file, and the answers can then differ.

---

## Part A. Verify the results and redo the analysis (no language model)

### A1. Everything in one command

```bash
python scripts/verify_results.py
```

The script only reads the stored files. Everything it recomputes goes into a
temporary folder, and nothing under `results/` or `data/` is written. (One of the
reused scripts prints "wrote results/final/statistics.json", but in this mode it
writes into the temporary copy.) It runs these checks:

| Step | What it checks |
|---|---|
| B  datasets | Both final datasets are regenerated from `config/final/*.yaml` and compared byte for byte with `data/generated/` (only the `created_at` time in `metadata.json` may differ) |
| C  validation | The dataset validation gate is rerun and compared with `results/final/validation/*.json` |
| D  rescoring | All 1,200 stored answers in `results/raw/` are scored again with the project evaluator and compared with `results/evaluated/*/downstream_metrics.jsonl` |
| E  statistics | `scripts/final_statistics.py` is rerun on a copy and compared with `results/final/statistics.json` and `near_match_diagnostic.json` |
| F  tables | `scripts/final_tables_figures.py` is rerun on a copy. The tables (CSV and Markdown) and the data behind every figure (`*.data.json`) are compared. The images are redrawn but not compared byte for byte, because they depend on the plotting library version. |
| G  independent | Retrieval recall and precision, mission accuracy, path F1, the correct-answer counts, the McNemar tests and the Holm correction are recomputed in plain Python, without the project code. They are checked against the stored scores and against the numbers printed in the thesis (Tables 10 and 11). |

The script ends with a summary such as `22 passed, 0 failed, 0 skipped`, and exits
with code 0 only if every check passed. A JSON report is written to the work folder.

### A2. Optional extra checks

```bash
# also rebuild the two vector indexes and rerun the retrieval-only stage
python scripts/verify_results.py --with-retrieval

# also run the unit tests (no language model, no Docker)
python scripts/verify_results.py --with-tests

# keep the recomputed files in a folder of your choice
python scripts/verify_results.py --workdir /tmp/verify --keep

# run only some checks, for example only the independent recomputation
python scripts/verify_results.py --skip B C D E F
```

`--with-retrieval` (step H) needs faiss and the embedding model. It compares the
retrieved edges for all 600 question-method pairs per condition with
`results/final/retrieval/`. The rebuilt index file can differ at byte level with
other library versions or CPUs. This is reported as a skip, not a failure, and the
retrieval comparison decides.

### A3. The same checks by hand

```bash
# rescore the stored answers into a separate folder
python scripts/evaluate_results.py --experiment results/raw/final-clean \
    --dataset data/generated/missiongraph-e0dfba4f --output /tmp/eval/final-clean --no-plot
python scripts/evaluate_results.py --experiment results/raw/final-distractor \
    --dataset data/generated/missiongraph-0614e8a1 --output /tmp/eval/final-distractor --no-plot

# unit tests
python -m pytest -m "not llm and not integration"
```

Do not run `final_statistics.py`, `final_tables_figures.py` or `final_manifest.py`
directly in this repository. They always write into `results/final/` and would
replace the stored files. `verify_results.py` runs them safely on a copy.

---

## Part B. Redo the whole experiment

### B0. Work in a separate copy

The pipeline scripts write into fixed folders (`results/raw/`, `results/evaluated/`,
`results/final/`, `data/`). The generation step also skips any question that already
has an answer in `runs.jsonl`. A redo must therefore run in a fresh copy, with the
old outputs moved away:

```bash
git clone <this repository> missionrag-redo      # or copy the release folder
cd missionrag-redo
mkdir -p ../stored_outputs
mv results/raw results/evaluated results/final data/generated ../stored_outputs/
```

The configuration in `config/final/` and the prompt in `prompts/answer/v001.txt`
stay in place. They define the experiment.

### B1. Check the local model

```bash
python scripts/check_llm.py --model qwen3:4b-instruct
```

The digest printed must be the one given in Section 0. The original run also
checked the configuration and the prompt against the design that was fixed before
the run. That check is not included here, and the configuration and prompt in this
folder are the ones the run used.

### B2. Generate the datasets

```bash
python scripts/generate_dataset.py --config config/final/clean.yaml        # -> missiongraph-e0dfba4f
python scripts/generate_dataset.py --config config/final/distractor.yaml   # -> missiongraph-0614e8a1
python scripts/generate_dataset.py --config config/final/branching.yaml    # -> missiongraph-d5455667 (secondary)
```

The dataset id is a hash of the generator version and the configuration. The same
ids as above mean the same data.

### B3. Validate the two primary datasets

```bash
python scripts/final_validate_dataset.py --dataset data/generated/missiongraph-e0dfba4f \
    --condition clean --expected-seed 9001 --expected-distractors 0 \
    --out results/final/validation/clean.json
python scripts/final_validate_dataset.py --dataset data/generated/missiongraph-0614e8a1 \
    --condition distractor --expected-seed 9101 --expected-distractors 30 \
    --out results/final/validation/distractor.json
```

Both must print `PASS`. Do not continue if either one fails.

### B4. Build the vector indexes

```bash
python scripts/build_vector_index.py --dataset data/generated/missiongraph-e0dfba4f
python scripts/build_vector_index.py --dataset data/generated/missiongraph-0614e8a1
python scripts/build_vector_index.py --dataset data/generated/missiongraph-d5455667
```

The indexes are written to `data/indexes/<dataset-id>/`. The settings of the final run are
all-MiniLM-L6-v2, L2 normalisation and FAISS IndexFlatIP with 384 dimensions,
which are the script defaults.

### B5. Retrieval-only evaluation (no language model)

```bash
python scripts/pilot_retrieval.py --dataset data/generated/missiongraph-e0dfba4f \
    --output results/final/retrieval/clean
python scripts/pilot_retrieval.py --dataset data/generated/missiongraph-0614e8a1 \
    --output results/final/retrieval/distractor
python scripts/pilot_retrieval.py --dataset data/generated/missiongraph-d5455667 \
    --output results/final/retrieval/branching
```

This scores all four retrieval configurations on every question and also writes
the one-shot top-k sensitivity check (k = 9, 12, 16).

### B6. Generation with the local model (the long step)

```bash
python scripts/run_experiment.py --dataset data/generated/missiongraph-e0dfba4f \
    --experiment-id final-clean \
    --methods vector_rag iterative_vector_rag graph_rag oracle_graph
python scripts/run_experiment.py --dataset data/generated/missiongraph-0614e8a1 \
    --experiment-id final-distractor \
    --methods vector_rag iterative_vector_rag graph_rag oracle_graph
```

`--methods` must be given. The script default leaves out `iterative_vector_rag`.
The other defaults are the values of the final run, as recorded in
`results/raw/final-clean/manifest.json`:

| Setting | Value |
|---|---|
| model | `qwen3:4b-instruct` |
| temperature | 0 |
| seed | 42 |
| context window (`--num-ctx`) | 8192 |
| output limit (`--num-predict`) | 256 |
| vector top-k (`--top-k`) | 12 |
| graph max depth (`--max-depth`) | 12 |
| prompt | v001 |

Each command answers 150 questions × 4 methods = 600 generations. On the original
CPU-only machine an answer took between 13 and 28 seconds on average, depending on
the method. The run is append-only and can be restarted: an interrupted command
can simply be run again, and finished answers are skipped. Results go to
`results/raw/final-clean/` and `results/raw/final-distractor/`.

For a quick test before the long run, add `--max-per-depth 2 --experiment-id smoke-test`
(this gives 2 questions per depth in a separate folder).

### B7. Score the answers

```bash
python scripts/evaluate_results.py --experiment results/raw/final-clean \
    --dataset data/generated/missiongraph-e0dfba4f
python scripts/evaluate_results.py --experiment results/raw/final-distractor \
    --dataset data/generated/missiongraph-0614e8a1
```

The scores are written to `results/evaluated/final-clean/` and
`results/evaluated/final-distractor/`.

### B8. Statistics, tables, figures and manifest

```bash
python scripts/final_statistics.py         # statistics.json + near_match_diagnostic.json
python scripts/final_tables_figures.py     # results/final/tables/ and results/final/figures/
python scripts/final_manifest.py           # FINAL_RUN_MANIFEST.json (and a checksum list)
```

Two files of the original run were not produced by a script in this repository:

- `results/final/runtime-environment.json`: the output of the runtime check at the
  start of the run. `check_llm.py` prints the same information.
- `results/final/index-manifest.json`: the hashes of the built indexes.

`final_manifest.py` simply leaves a file out of the manifest when it is missing.

### B9. Check the redo

```bash
python scripts/verify_results.py --with-tests
```

In the redo folder this checks that the new outputs are consistent with each
other. Step G also compares the new numbers with the numbers in the thesis.
Expected outcome:

- **Datasets, indexes and retrieval** should be identical to the original run,
  because they are fully deterministic.
- **The model answers will not all be identical**, even with the same model digest,
  Ollama version, temperature 0 and seed 42. The original run shows this. Graph RAG
  and the Oracle sent the model exactly the same prompt for all 150 questions in
  each condition, yet the answer text differed in 21 of 150 (clean) and 19 of 150
  (distractor) questions. Almost always one identifier in the path was copied
  differently. The mission was correct in every case. Expect the mission-level results to repeat
  and the path-level numbers (exact match, path F1, unsupported rates) to move a
  little. Step G will point out which counts no longer match the thesis.

To compare the new outputs with the stored ones directly:

```bash
diff <(python -c "import json;print(json.dumps(json.load(open('results/final/statistics.json'))['mission_accuracy'],indent=1))") \
     <(python -c "import json;print(json.dumps(json.load(open('../stored_outputs/final/statistics.json'))['mission_accuracy'],indent=1))")
sha256sum data/generated/missiongraph-e0dfba4f/questions.jsonl ../stored_outputs/generated/missiongraph-e0dfba4f/questions.jsonl
```

---

## Part C. Supplementary post hoc analyses (tag thesis-release-v2)

These analyses were added after the supervisor's review. They never change the
files of the final run. Everything goes to `results/supplementary/`.

### C1. Rescoring and graph-only baseline (no language model, about 1 minute)

```bash
python -m pytest tests/unit/test_path_rescoring.py -q   # 11 hand-checked scorer cases
python scripts/supplementary_analysis.py
```

The script rescores the 1,200 stored answers with the stricter path metrics
(end-to-end path F1, direction-aware validity, evidence grounding), computes the
graph-only baseline (mission and path read from the Graph RAG evidence without the
model), and writes the tables `S1` to `S8`, the figures and
`SUPPLEMENTARY_SUMMARY.json`. It also includes the matched dense control when its
runs are present. This is rescoring, not a new model run.

### C2. Matched dense control (new model runs, about 1.5 hours on a CPU)

```bash
python scripts/build_vector_index.py --dataset data/generated/missiongraph-e0dfba4f
python scripts/build_vector_index.py --dataset data/generated/missiongraph-0614e8a1
bash scripts/supplementary_run_host_seeded.sh
python scripts/supplementary_analysis.py
```

One-shot dense retrieval with the canonical host identifier as the query, over the
DEPENDS_ON documents only (a combined control: both the query and the corpus
change). Same model digest, prompt, generation settings and 12-document budget as
the final run. 150 questions per condition, 300 generations. The stored runs are in
`results/supplementary/raw/`. A rerun can give slightly different answers, as
explained in B9.

---

## File map

| What | Where |
|---|---|
| Configuration of the final run | `config/final/` |
| Prompt | `prompts/answer/v001.txt` |
| Datasets | `data/generated/missiongraph-e0dfba4f/` (clean), `missiongraph-0614e8a1/` (distractor) |
| Model answers (one record per generation) | `results/raw/final-*/runs.jsonl` |
| Scores per answer | `results/evaluated/final-*/downstream_metrics.jsonl` |
| Retrieval-only results | `results/final/retrieval/<condition>/` |
| Statistics | `results/final/statistics.json`, `near_match_diagnostic.json` |
| Tables and figures | `results/final/tables/`, `results/final/figures/` |
| Run manifests | `results/raw/final-*/manifest.json` |
| Supplementary analyses (post hoc) | `results/supplementary/` |
