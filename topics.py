"""Topic taxonomy + avoid-term expansion.

Why this exists: the collected data is mostly skincare/beauty (plus some
travel/fashion/grooming from the original search queries), and exact-word
matching made brief changes fail silently — "fitness" matched 3 eligible
creators while gym/workout/yoga captions sat unmatched, "gaming" matched
2, and the phrase "tech reviews" matched almost nothing because captions
say "phone review", not that exact phrase.

Matching is tiered and disclosed, never silent:
  tier 0  exact brief words
  tier 1  synonyms of the same topic (fitness -> gym, workout, yoga...)
  tier 2  related topics (gaming -> tech; cooking -> fitness...)
The planner uses the smallest tier with a workable pool (>= MIN_POOL
creators passing the avoid list) and the app tells the manager which tier
was used and how many creators matched exactly. If even tier 2 is too
small, the funnel shows the counts and what data would fix it — there is
no bare "No valid plan" any more.

Avoid terms expand the same way (cure -> medical claims etc.), because
"avoid: cure" must also catch "clinically proven" / "heals acne", and
"avoid: extreme dieting" must catch "crash diet". Expansion is narrow on
purpose: "treatment" is NOT a cure synonym here (hair treatment is a
normal beauty topic), and "healing" is not either (healing journey).
"""
import re

MIN_POOL = 12  # smallest candidate pool the planner widens to reach

# canonical topic -> (synonyms, related canonical topics)
TAXONOMY = {
    "skincare": (["skincare", "skin care", "sunscreen", "serum", "moisturizer",
                  "moisturiser", "acne", "glow", "glowing skin", "facial",
                  "cleanser", "toner", "dermat", "spf"],
                 ["beauty", "grooming"]),
    "beauty": (["beauty", "makeup", "lipstick", "foundation", "mascara",
                "eyeliner", "blush", "hair", "hairstyle", "nail", "nails",
                "perfume", "fragrance", "beauty haul"],
               ["skincare", "fashion"]),
    "grooming": (["grooming", "beard", "shaving", "mens grooming", "men's grooming",
                  "haircut", "styling"],
                 ["beauty", "skincare", "fashion"]),
    "fashion": (["fashion", "outfit", "outfits", "ootd", "saree", "dress",
                 "style", "styling", "lookbook", "haul", "kurti", "lehenga",
                 "ethnic wear", "street style"],
                ["beauty", "travel"]),
    "travel": (["travel", "trip", "journey", "tour", "vacation", "holiday",
                "travel vlog", "road trip", "destination", "hotel", "flight"],
               ["outdoor", "fashion"]),
    "outdoor": (["outdoor", "outdoors", "trekking", "trek", "camping", "camp",
                 "hiking", "hike", "nature", "mountain", "mountains", "beach",
                 "adventure"],
                ["travel", "fitness"]),
    "fitness": (["fitness", "gym", "workout", "exercise", "yoga", "protein",
                 "muscle", "weight loss", "healthy", "health", "running",
                 "cardio", "strength", "diet plan", "nutrition"],
                ["cooking", "outdoor"]),
    "cooking": (["cooking", "recipe", "recipes", "kitchen", "chef", "snack",
                 "snacks", "meal", "meals", "food", "baking", "breakfast",
                 "lunch", "dinner", "protein snack", "high protein"],
                ["fitness"]),
    "gaming": (["gaming", "gameplay", "gamer", "game", "games", "bgmi",
                "pubg", "free fire", "valorant", "minecraft", "esports",
                "gta", "fortnite", "roblox", "ps5", "xbox"],
               ["tech", "entertainment"]),
    "tech": (["tech", "technology", "gadget", "gadgets", "smartphone",
              "iphone", "android", "laptop", "headphones", "earbuds",
              "headset", "unboxing", "tech review", "phone review",
              "camera", "speaker", "smartwatch"],
             ["gaming", "entertainment"]),
    "entertainment": (["entertainment", "comedy", "funny", "challenge",
                       "prank", "vlog", "daily vlog", "shorts", "reels"],
                      ["gaming", "travel", "fashion"]),
    "education": (["education", "study", "exam", "neet", "jee", "upsc",
                   "tutorial", "learn", "course", "student", "students",
                   "college", "school"],
                  ["tech"]),
    "finance": (["finance", "money", "investing", "stock", "stocks",
                 "business", "startup", "budget", "saving", "savings"],
                ["education", "tech"]),
    "music": (["music", "song", "songs", "singing", "dance", "dancing",
               "cover song", "guitar", "piano"],
              ["entertainment", "fashion"]),
}

# Brief wording -> canonical topic. Includes the brief's sample briefs:
# sunscreen (skincare/beauty/outdoor), gaming headset (gaming/tech
# reviews), high-protein snack (fitness/cooking).
ALIASES = {
    "skin care": "skincare", "sunscreen": "skincare", "sun protection": "skincare",
    "makeup": "beauty", "cosmetics": "beauty", "haircare": "beauty",
    "hair care": "beauty", "mens grooming": "grooming", "men's grooming": "grooming",
    "outfits": "fashion", "style": "fashion", "clothing": "fashion",
    "trips": "travel", "tourism": "travel", "trekking": "outdoor",
    "camping": "outdoor", "hiking": "outdoor", "adventure": "outdoor",
    "gym": "fitness", "workout": "fitness", "health": "fitness",
    "healthy living": "fitness", "nutrition": "fitness", "protein": "fitness",
    "food": "cooking", "recipes": "cooking", "recipe": "cooking",
    "snacks": "cooking", "snack": "cooking", "high protein": "cooking",
    "high-protein": "cooking", "protein snack": "cooking",
    "games": "gaming", "game": "gaming", "esports": "gaming",
    "gaming headset": "gaming", "headset": "tech", "headphones": "tech",
    "tech reviews": "tech", "tech review": "tech", "technology": "tech",
    "technology reviews": "tech", "gadgets": "tech", "gadget": "tech",
    "electronics": "tech", "students": "education", "student": "education",
    "comedy": "entertainment", "vlogs": "entertainment", "vlog": "entertainment",
}

# Avoid wording -> expanded terms that must also be filtered out.
AVOID_GROUPS = {
    "cure": ["cure", "cures", "cured", "heal", "heals", "medical claim",
             "medical claims", "clinically proven", "doctor approved",
             "dermatologist approved", "guaranteed results", "permanent cure",
             "miracle cure"],
    "medical claims": ["medical claim", "medical claims", "cure", "cures",
                       "heal", "heals", "clinically proven",
                       "doctor approved", "dermatologist approved",
                       "guaranteed results", "miracle cure"],
    "medical claim": None,          # -> medical claims group
    "violent": ["violent", "violence", "blood", "bloody", "kill", "killing",
                "gun", "guns", "weapon", "weapons", "murder", "war"],
    "violence": None,               # -> violent group
    "adult": ["adult", "18+", "nsfw", "sexy", "hot girl", "bikini"],
    "extreme dieting": ["extreme dieting", "extreme diet", "crash diet",
                        "starve", "starving", "starvation", "pro ana",
                        "anorexia", "bulimia", "lose weight fast",
                        "weight loss in 7 days", "detox tea"],
    "dieting": None,                # -> extreme dieting group
    "alcohol": ["alcohol", "beer", "wine", "whisky", "whiskey", "vodka",
                "drunk", "party drink"],
    "gambling": ["gambling", "betting", "casino", "poker", "lottery",
                 "betting app"],
    "tobacco": ["tobacco", "cigarette", "smoking", "vape", "vaping", "hookah"],
}
_AVOID_ALIAS = {"medical claim": "medical claims", "violence": "violent",
                "dieting": "extreme dieting"}


def _norm(term):
    return re.sub(r"\s+", " ", str(term).strip().lower().strip("#"))


def canonical(term):
    t = _norm(term)
    if t in TAXONOMY:
        return t
    if t in ALIASES:
        return ALIASES[t]
    # "gaming videos", "fitness tips" etc.: first word may be the topic.
    first = t.split(" ")[0] if t else ""
    if first in TAXONOMY:
        return first
    if first in ALIASES:
        return ALIASES[first]
    return None


def expand_keywords(keywords):
    """Tiered term sets for brief keywords.

    Returns dict with exact / synonym / related term lists (each tier
    includes the previous), canonical topics found, and unknown words
    (kept as exact terms so nothing the manager typed is dropped)."""
    exact, canonicals, unknown = [], [], []
    for kw in keywords or []:
        t = _norm(kw)
        if not t:
            continue
        exact.append(t)
        c = canonical(t)
        if c:
            if c not in canonicals:
                canonicals.append(c)
        else:
            unknown.append(t)
    synonym = list(exact)
    for c in canonicals:
        for term in TAXONOMY[c][0]:
            if term not in synonym:
                synonym.append(term)
    related = list(synonym)
    related_topics = []
    for c in canonicals:
        for r in TAXONOMY[c][1]:
            if r not in canonicals and r not in related_topics:
                related_topics.append(r)
                for term in TAXONOMY[r][0]:
                    if term not in related:
                        related.append(term)
    return dict(exact=exact, synonym=synonym, related=related,
                canonicals=canonicals, related_topics=related_topics,
                unknown=unknown)


def expand_avoid(avoid):
    """Expanded avoid terms + which brief words they came from."""
    terms, groups = [], {}
    for a in avoid or []:
        t = _norm(a)
        if not t:
            continue
        key = _AVOID_ALIAS.get(t, t)
        group = AVOID_GROUPS.get(key) or [t]
        groups[t] = group
        for term in group:
            if term not in terms:
                terms.append(term)
    return terms, groups


_PATTERNS = {}


def _pattern(term):
    if term not in _PATTERNS:
        _PATTERNS[term] = re.compile(rf"\b{re.escape(term)}\b")
    return _PATTERNS[term]


def matched_terms(text, terms):
    """Terms from `terms` present in lowercased caption text."""
    return [t for t in terms if t and _pattern(t).search(text)]


def has_any(text, terms):
    return any(t and _pattern(t).search(text) for t in terms)
