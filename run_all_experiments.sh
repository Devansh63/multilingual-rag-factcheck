#!/bin/bash
# Runs all experiments in order. Edit the BASE variable to point to your checkout.
# Launch with: nohup bash run_all_experiments.sh &
# Logs go to: /tmp/concrete_run_all.log

BASE="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$BASE/.venv/bin/python3"
SRC="$BASE/src"
OUT="$BASE/outputs"
LOGFILE="/tmp/concrete_run_all.log"

exec >> "$LOGFILE" 2>&1

echo "========================================"
echo "Starting all experiments: $(date)"
echo "========================================"

# 1. Baseline eval on zeroshot split
echo "[1] Baseline zeroshot eval: $(date)"
cd "$SRC" && "$PYTHON" test.py \
  --checkpoint_path "$OUT/best.pt" \
  --test_path "$BASE/data/x-fact/zeroshot.tsv" \
  --retrieval_dir "$BASE/CORA/mDPR/retrieved_docs/" \
  --model_name bert-base-multilingual-cased \
  --pred_output "$OUT/test_pred_baseline_zeroshot.json"

# 2. Per-language F1 breakdown
echo "[2] Per-language breakdown: $(date)"
cd "$SRC" && "$PYTHON" perlang_analysis.py \
  --test_path "$BASE/data/x-fact/zeroshot.tsv" \
  --pred_path "$OUT/test_pred_baseline_zeroshot.json"

# 3. Top-k sweep (first 500 examples)
echo "[3] Top-k sweep: $(date)"
cd "$SRC" && "$PYTHON" topk_analysis.py \
  --checkpoint_path "$OUT/best.pt" \
  --test_path "$BASE/data/x-fact/zeroshot.tsv" \
  --retrieval_dir "$BASE/CORA/mDPR/retrieved_docs/" \
  --model_name bert-base-multilingual-cased \
  --max_examples 500

# 4. Bengali Wikipedia BM25 - build evidence then eval
echo "[4] Bengali BM25 build: $(date)"
cd "$SRC" && "$PYTHON" build_bengali_evidence.py \
  --retrieval_dir "$BASE/CORA/mDPR/retrieved_docs/" \
  --data_dir "$BASE/data/x-fact/" \
  --output_dir "$BASE/CORA/mDPR/retrieved_docs_bengali/"

echo "[4b] Bengali BM25 eval: $(date)"
cd "$SRC" && "$PYTHON" test.py \
  --checkpoint_path "$OUT/best.pt" \
  --test_path "$BASE/data/x-fact/zeroshot.tsv" \
  --retrieval_dir "$BASE/CORA/mDPR/retrieved_docs_bengali/" \
  --model_name bert-base-multilingual-cased \
  --pred_output "$OUT/pred_wiki_bn.json"

# 5. Albanian Wikipedia BM25 - build evidence then eval
echo "[5] Albanian BM25 build: $(date)"
cd "$SRC" && "$PYTHON" build_albanian_evidence.py \
  --retrieval_dir "$BASE/CORA/mDPR/retrieved_docs/" \
  --data_dir "$BASE/data/x-fact/" \
  --output_dir "$BASE/CORA/mDPR/retrieved_docs_albanian/"

echo "[5b] Albanian BM25 eval: $(date)"
cd "$SRC" && "$PYTHON" test.py \
  --checkpoint_path "$OUT/best.pt" \
  --test_path "$BASE/data/x-fact/zeroshot.tsv" \
  --retrieval_dir "$BASE/CORA/mDPR/retrieved_docs_albanian/" \
  --model_name bert-base-multilingual-cased \
  --pred_output "$OUT/pred_wiki_sq.json"

# 6. Bengali BBC+Wikipedia combination
echo "[6] Bengali combination eval: $(date)"
cd "$SRC" && "$PYTHON" combine_evidence.py \
  --lang bn \
  --bbc_dir "$BASE/CORA/mDPR/retrieved_docs/" \
  --wiki_dir "$BASE/CORA/mDPR/retrieved_docs_bengali/" \
  --output_dir "$BASE/CORA/mDPR/retrieved_docs_bengali_combined/" \
  --data_dir "$BASE/data/x-fact/"

# 7. Norwegian dense retrieval - build then eval
echo "[7] Norwegian dense build: $(date)"
cd "$SRC" && "$PYTHON" build_dense_evidence.py \
  --retrieval_dir "$BASE/CORA/mDPR/retrieved_docs/" \
  --data_dir "$BASE/data/x-fact/" \
  --output_dir "$BASE/CORA/mDPR/retrieved_docs_norwegian_dense/"

echo "[7b] Norwegian dense eval: $(date)"
cd "$SRC" && "$PYTHON" test.py \
  --checkpoint_path "$OUT/best.pt" \
  --test_path "$BASE/data/x-fact/zeroshot.tsv" \
  --retrieval_dir "$BASE/CORA/mDPR/retrieved_docs_norwegian_dense/" \
  --model_name bert-base-multilingual-cased \
  --pred_output "$OUT/pred_norwegian_dense.json"

# 8. Per-label error analysis
echo "[8] Per-label analysis: $(date)"
cd "$SRC" && "$PYTHON" perlabel_analysis.py \
  --test_path "$BASE/data/x-fact/zeroshot.tsv" \
  --pred_path "$OUT/test_pred_baseline_zeroshot.json"

echo "========================================"
echo "ALL DONE: $(date)"
echo "========================================"
