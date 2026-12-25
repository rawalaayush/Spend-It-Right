#!/usr/bin/env bash
# Reproduce the main results safely: tuning scores + smoke test.
# Does NOT touch the final-test window (evaluate.py --final / backtest.py):
# run those once, after freezing code and models (Day 12).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f data/posts.csv ]; then
  echo "data/posts.csv missing — collect it with collect_youtube.py first." >&2
  exit 1
fi
python evaluate.py
python smoke_test.py
echo "Done. Start the app with: streamlit run app.py"
