# v10 — Dark/light theme toggle, default blue

## Why
v9 pinned the light theme in `.streamlit/config.toml` to keep contrast
readable after removing the busy background. That unintentionally removed
the viewer's dark/light choice. v10 restores the choice in the app itself.

## What changed
- Sidebar top now has a **🎨 Theme** toggle: **☀️ Light (blue)** — the
  default — and **🌙 Dark** (deep blue/navy).
- Default look is blue: blue gradient background, blue hero banner, blue
  primary buttons/accents (config primaryColor `#2563eb`).
- Both themes style background, sidebar, cards, metrics, inputs, tabs,
  expanders, alerts, chat and the floating Ask AI / go-to-top buttons.
  Plain background, Ask AI pill and go-to-top are unchanged.
- Theme choice lives in session state: switching never loses the plan,
  chat history or brief inputs.
- No model/planner/logic changes. Data tables and the chart keep their
  light rendering in both themes (readable dark-on-light).

## Tests (local)
- AppTest: default Light (blue) → Make plan 5 creators / 8 posts /
  ₹10,00,000 / 46.4L → switch Dark (same metrics) → Ask AI why-question
  answered → switch back Light (same metrics). Zero exceptions.
- Playwright Chromium screenshots (home/plan/chat, both themes) visually
  checked for contrast; fixed dark-mode metric delta, number-input
  buttons, download button and chat input colours.
- smoke_test.py PASSED.

## Upload (changed files only)
Prerequisite: v8 (caption features) and v9 files already uploaded.
- `app.py` → repo root (replace)
- `.streamlit/config.toml` → `.streamlit/` folder (replace)
- `CHANGES-v10.md` → repo root (notes)
Everything else stays unchanged, including `data/` (creators.csv,
posts.csv). Then reboot the Streamlit app and verify the toggle live.

Note: presentation/video screenshots are stale (old background/numbers);
regenerate before submitting.
