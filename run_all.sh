#!/bin/bash
# ContrastIoT -- complete experiment pipeline. Every step resumes after
# an interruption: re-run the same command and finished work is kept.
#
#   PYTHON=$(which python) RAGAS_PYTHON=/path/to/venv-ragas/bin/python CONTRASTIOT_DATA_DIR=/path/to/data \
#     bash run_all.sh 2>&1 | tee logs/run_all.out
#
# PHASE=paper    only rebuild the tables and figures of the paper from the distributed results
#                (no dataset, no GPU, no LLM needed)
# PHASE=llmfree  stop after the LLM-free steps (0-2)
# PHASE=all      (default) run everything
set -eu
cd "$(dirname "$0")"
mkdir -p logs
PY=${PYTHON:-python}
RAGAS=${RAGAS_PYTHON:-python}
PHASE=${PHASE:-all}
OLLAMA=${OLLAMA_URL:-http://localhost:11434}
DS="wustl_ehms2020 rtiot2022 cicids2017"            # smallest first
E=experiments

step() { echo "=== $(date '+%F %T') $*"; "$@"; }

if [ "$PHASE" = "paper" ]; then
  step $PY $E/s9_paper_outputs.py; echo DONE; exit 0
fi

step $PY -m pytest tests -q                                      # unit tests (seconds)

# ---------------------------------------------------------------- LLM-free part
step $PY $E/s0_data_audit.py --datasets $DS                     # data audit; preprocessed splits
for d in $DS; do
  step $PY $E/s1_encode.py --dataset $d                          # Stage 1 encoder, five seeds
  step $PY $E/s1_records.py --dataset $d                         # Stage 2 memories + retrieval records
done
step $PY $E/s2_representation.py --datasets $DS                 # encoder diagnostics, retrieval confidence
[ "$PHASE" = "llmfree" ] && { echo "LLM-FREE PART DONE"; exit 0; }

# ---------------------------------------------------------------- LLM part (Ollama: mistral)
for m in mistral qwen2.5:14b nomic-embed-text; do
  curl -sf "$OLLAMA/api/tags" | grep -q "\"$m" || { echo "Ollama model '$m' missing (ollama pull $m)"; exit 1; }
done
for d in $DS; do step $PY $E/s1_records.py --dataset $d --llm; done    # LLM answers, seed 42
step $PY $E/s3_cascade.py --datasets $DS                        # threshold selection, test results, ablations
step $PY $E/s5_baselines.py --datasets $DS                      # supervised baselines
step $PY $E/s6_faiss.py                                          # FAISS index scalability
step $PY $E/s4_latency.py --datasets $DS                        # latency and cost (live LLM calls)
step $PY $E/s7_ragas_export.py export --datasets $DS            # RAGAS inputs (no LLM call)

# ---------------------------------------------------------------- RAGAS (Ollama: qwen2.5:14b, nomic-embed-text)
step $RAGAS $E/s8_ragas.py --url "$OLLAMA"
step $PY $E/s7_ragas_export.py report                           # RAGAS report
step $PY $E/s9_paper_outputs.py                                  # all tables and figures of the paper
echo ALL_DONE
