# v9 — UI polish: plain background, Ask AI chat icon, go-to-top

Changed-files-only ZIP (on top of v8). If v8 is not uploaded yet, upload the
v8 files first — this app.py already contains the v8 caption-feature UI text
and needs the v8 core/planner/validation files.

## Files in this ZIP (upload each to the same path in GitHub)
- `app.py` → repo root (replace)
- `.streamlit/config.toml` → NEW folder `.streamlit/` in repo root (create it)
- `CHANGES-v9.md` → repo root (notes only, optional)

Everything else stays unchanged — do not delete data/, posts.csv, or any
other file.

## What changed (UI only, no model/planner/logic changes)
1. Plain cooler background: removed the dotted/glow patterned background.
   One calm light gradient (#eef3ff → #f6f9ff → #eaf6f7), plain sidebar,
   white metric cards. Theme pinned light in .streamlit/config.toml so text
   contrast stays correct even if the viewer's system is in dark mode.
2. 🤖 Ask AI floating button (bottom-right): chat is hidden by default for a
   cleaner page. Click it to open the question/answer chat (input box +
   history); click ✕ Close chat to hide it again. All chat behaviour is
   unchanged: why/why-not answers, budget-cut re-plan, cached plan, token
   footer. Questions tab still shows history and has an "Open Ask AI chat"
   button. Home screen hints at the icon.
3. ⬆ Go-to-top floating button (bottom-right, below Ask AI): appears after
   scrolling down, smooth-scrolls back to the top on click.

## Tests (local)
- AppTest: chat hidden by default (0 chat inputs) → Ask AI opens it →
  Make plan 5 creators/8 posts/₹10,00,000/46.4L → why-question answered →
  budget cut to ₹6,00,000 re-planned (5/9/21.6L) → Close chat hides input.
  Zero exceptions.
- Playwright (real Chromium, local server): home/plan/chat screenshots
  checked — plain background, readable contrast, Ask AI pill bottom-right,
  go-to-top appears after scroll (opacity 0.96) and click returns
  scrollTop to 0, chat input appears only when open.
- smoke_test.py PASSED.

Note: presentation/video screenshots now show the old background and IDs —
regenerate before submitting. First plan still ~30s cold (v8 training);
warm the app before demo.
