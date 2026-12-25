"""Regenerate the pre-trained Influencer Intel artifacts in models/.

Run after any change to data/posts.csv or the Intel model:
    python train_models.py
The app loads these instead of training on the first visit (~45s on
Streamlit Cloud -> a few seconds). Artifacts are produced by the exact
train_intel() call the app used to make at runtime, so plan numbers do
not change. If the artifacts ever mismatch the data, the app detects it
(intel_meta.json) and falls back to training.
"""
import time
import pandas as pd
from core import load, train_intel, save_intel_artifact


def main():
    posts, _ = load()
    # Same "upto" the app uses: latest post + 1 day, minus 7 days
    # (single-collection-date rule).
    upto = posts.date.max() + pd.Timedelta(days=1) - pd.Timedelta(days=7)
    t = time.time()
    models, widen = train_intel(posts, upto)
    meta = save_intel_artifact(models, widen, posts, upto)
    print(f"trained in {time.time() - t:.1f}s, widen={widen:.4f}")
    print("wrote models/:", meta)


if __name__ == "__main__":
    main()
