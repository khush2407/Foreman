#!/usr/bin/env bash
# Real-data validation study. Run from anywhere: bash realdata/run_all.sh
# Needs: pip install -r requirements.txt   (and the raw data, see download.py)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs/results outputs/figures data/clean

python3 download.py scania metropt3        # PHM 2010: see README (Kaggle mirror)
for s in 01_scania 02_metropt3 03a_phm2010_features 03b_phm2010_model 04_ai4i_same_harness 05_compare; do
  echo ""; echo ">>> ${s}.py"
  python3 "${s}.py" | tee "outputs/results/log_${s}.txt"
done
echo "done: $(ls outputs/figures/*.png | wc -l) figures, $(ls outputs/results/*.csv | wc -l) tables"
