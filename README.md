# Spend It Right prototype

    pip install -r requirements.txt
    bash run_all.sh          # demo data (if none), tuning scores, agent and plan tests
    streamlit run app.py
    export ANTHROPIC_API_KEY=...   # optional, turns on the language model

Real data: replace data/posts.csv (creator_id,date,caption,views) and data/creators.csv
(creator_id,followers), and delete data/SYNTHETIC. Set KEY and AVOID in backtest.py.
evaluate.py --final and backtest.py use the final test window: run only after freezing.

## Still to do
Real data collection, the 200-post LLM baseline, LLM cost in rupees, caption features,
deployment, report and video.
Declare AI coding tools used (Claude).
