# v7 — Creator names backfilled (380/380)

## Kya hua
- `data/creators.csv` mein ab har creator ka asli channel naam hai —
  **380/380 named**, koi failure nahi, koi rate-limit/block nahi.
- Naam bina YouTube API key ke mile: har channel ke public RSS feed
  (`youtube.com/feeds/videos.xml?channel_id=…`) se, 2026-12-25 ko,
  sequential 0.4s delay ke saath.
- RSS feed mein handle (@…) nahi hota, isliye `handle` column khaali hai;
  app naam dikhata hai, handle sirf API-key wale backfill se aayega.
- `creator_id`, `followers`, `collected` bilkul unchanged (verify kiya:
  same order, same values). Naye columns: `name`, `handle` (end mein).
- Examples: Dr. Rakshita Singh, Nofilternehu, What The Dude,
  Shruthi Bavisetti, Himi Khandelwal, HEAD 2 TOE.
- Default plan ab IDs ki jagah naam dikhata hai: Grincy Gandhi,
  Vibhasree, Baishali, Sanjana, Tejasvi Rajput, RJ BINCY.
  Rejected tab mein bhi naam (Megan and Ben, Aylen Park, …).

## Code changes
- `collect_youtube.py --backfill-names`: bina `YT_KEY` ke ab API key nahi
  maangta — public RSS fallback use karta hai (name only, checkpointed
  har 25 creators par, 403/429 par ruk jata hai). Key ho toh pehle jaisa
  Data API path (name + handle).
- `README.md`: names ki provenance note (source, date, followers unchanged).

## Tests
- `smoke_test.py` PASSED — default plan 6 creators/10 posts/₹10,00,000,
  expected 42,39,288, limits ✓ (numbers pehle jaise hi, naam model input nahi).
- AppTest: Make plan, zero exceptions; Plan/Agents/Rejected tables mein
  Creator column mein naam, IDs nahi.

## Upload steps
1. Zip ki files GitHub par upload karo — `data/creators.csv` sahi folder
   (`data/`) mein jana chahiye, baaki root par.
2. Streamlit app reboot karo.
3. Make plan karke dekho — plan table mein naam dikhne chahiye.

## Note
Presentation aur demo video mein "creator names pending" limitation likha
hai — woh ab purana ho gaya hai. Submit karne se pehle presentation ki
limitations slide aur video screenshots regenerate karne chahiye taaki
naam wali screens dikhen.
