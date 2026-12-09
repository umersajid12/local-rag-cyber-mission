#!/usr/bin/env bash
# Supplementary matched dense control (post hoc, item C of the revision guide).
# Runs host_seeded_vector_rag on all 150 primary questions of the clean and the
# distractor dataset with the final model, prompt and generation settings.
# Output goes to results/supplementary/raw/; the final results are not touched.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
for pair in "clean:missiongraph-e0dfba4f" "distractor:missiongraph-0614e8a1"; do
  cond=${pair%%:*}
  ds=${pair#*:}
  exp="supplementary-host-seeded-${cond}"
  $PY scripts/run_experiment.py \
    --dataset "data/generated/${ds}" \
    --index "data/indexes/${ds}" \
    --methods host_seeded_vector_rag \
    --model qwen3:4b-instruct \
    --experiment-id "${exp}" \
    --output "results/supplementary/raw/${exp}" \
    --top-k 12 --num-ctx 8192 --num-predict 256 --seed 42
  echo "EXIT ${cond}=$?"
done
echo FINISHED
