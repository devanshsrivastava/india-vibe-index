"""
agents/news_agent.py — v2
--------------------------
Unified News Sentiment Agent — replaces both agmarknet_agent and old news_agent.

Three sub-scores from one agent, one source, zero API keys:

  food_news_score      — food price anxiety (tomato/onion/dal headlines)
  employment_score     — job loss, layoffs, unemployment coverage
  general_anxiety_score — recession, EMI, inflation, overall economic worry

Why news instead of mandi prices?
  The vibe index measures PERCEPTION not reality. When tomato hits ₹80/kg,
  what moves people's vibes is the flood of headlines and WhatsApp forwards
  — not the wholesale price at Nashik mandi. News volume IS the vibe signal.

Source: Google News India RSS — free, no auth, covers all major Indian outlets
        in both Hindi and English.
"""

import httpx
import feedparser
import asyncio
from datetime import datetime, timedelta, date
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Query definitions — three categories, each with weight
# (query, language, weight, category)
# ---------------------------------------------------------------------------

QUERIES = [
    # --- Food price anxiety ---
    ("tomato price hike",          "hi", 1.5, "food"),
    ("onion price rise India",     "en", 1.5, "food"),
    ("sabzi mehang",               "hi", 1.4, "food"),   # vegetables expensive
    ("dal price increase India",   "en", 1.3, "food"),
    ("khaane ka daam badha",       "hi", 1.3, "food"),   # food prices rose
    ("petrol diesel mehanga",      "hi", 1.4, "food"),   # fuel expensive
    ("petrol price hike India",    "en", 1.3, "food"),
    ("cooking oil price India",    "en", 1.2, "food"),
    ("grocery expensive India",    "en", 1.2, "food"),
    ("mehangai",                   "hi", 1.5, "food"),   # inflation/price rise

    # --- Employment anxiety ---
    ("job loss India layoffs",     "en", 1.5, "employment"),
    ("unemployment India",         "en", 1.4, "employment"),
    ("rozgar nahi",                "hi", 1.4, "employment"),  # no jobs
    ("fresher no job India",       "en", 1.3, "employment"),
    ("tech layoffs India",         "en", 1.3, "employment"),
    ("salary cut India",           "en", 1.2, "employment"),
    ("naukri nahi mil rahi",       "hi", 1.3, "employment"),  # can't find job

    # --- General economic anxiety ---
    ("India recession",            "en", 1.3, "general"),
    ("EMI burden India",           "en", 1.3, "general"),
    ("India inflation",            "en", 1.2, "general"),
    ("garibi India",               "hi", 1.2, "general"),     # poverty
    ("loan default India",         "en", 1.3, "general"),
    ("rent increase India",        "en", 1.1, "general"),
    ("ghar ka kiraya badha",       "hi", 1.2, "general"),     # rent went up
    ("economic slowdown India",    "en", 1.2, "general"),
]

GNEWS_RSS = (
    "https://news.google.com/rss/search"
    "?q={query}&hl={lang}-IN&gl=IN&ceid=IN:{lang}"
)

LOOKBACK_DAYS = 7


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------

class NewsSnapshot(BaseModel):
    fetched_at: datetime
    week_ending: date

    # Three sub-scores (0-100 each)
    food_news_score: float        # Food price anxiety from news volume
    employment_score: float       # Job market anxiety from news volume
    general_anxiety_score: float  # Broader economic anxiety

    # Combined score (weighted average)
    anxiety_score_raw: float

    # Top keywords for narrator context
    top_keywords: list[str]
    query_breakdown: dict[str, int]  # {query: article_count}

    # Raw article counts per category
    food_articles: int
    employment_articles: int
    general_articles: int
    total_articles: int


# ---------------------------------------------------------------------------
# Fetch one RSS feed
# ---------------------------------------------------------------------------

@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(min=1, max=4),
    reraise=False,
)
async def fetch_query(
    client: httpx.AsyncClient,
    query: str,
    lang: str,
) -> tuple[str, list[dict]]:
    """Fetch Google News RSS for one query. Returns (query, recent_articles)."""
    url = GNEWS_RSS.format(query=query.replace(" ", "+"), lang=lang)

    try:
        response = await client.get(
            url,
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "IndiaVibeIndex/2.0 (economic research)"},
        )
        response.raise_for_status()

        feed = await asyncio.to_thread(feedparser.parse, response.text)
        cutoff = datetime.utcnow() - timedelta(days=LOOKBACK_DAYS)

        recent = [
            entry for entry in feed.entries
            if hasattr(entry, "published_parsed")
            and entry.published_parsed
            and datetime(*entry.published_parsed[:6]) > cutoff
        ]

        logger.debug(f"  '{query}' ({lang}): {len(recent)} articles")
        return query, recent

    except Exception as e:
        logger.debug(f"RSS failed for '{query}': {e}")
        return query, []


# ---------------------------------------------------------------------------
# Normalise article count to 0-100 score
# ---------------------------------------------------------------------------

def articles_to_score(
    weighted_sum: float,
    baseline: float = 80.0,
    scale: float = 60.0,
) -> float:
    """
    Convert weighted article sum to 0-100 score.

    baseline: weighted sum that maps to score=50 (neutral)
    scale:    weighted sum change that moves score by 25 points

    So: at baseline → 50, at baseline+scale → 75, at baseline-scale → 25
    """
    score = 50 + ((weighted_sum - baseline) / scale * 25)
    return round(max(0.0, min(100.0, score)), 1)


# ---------------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------------

async def run_news_agent(session: AsyncSession | None = None) -> NewsSnapshot:
    """
    Fetch all queries in parallel, split into three category scores.

    Returns NewsSnapshot with food_news_score, employment_score,
    general_anxiety_score — ready for the Fusion Agent.
    """
    logger.info("=== News Agent v2 starting ===")

    async with httpx.AsyncClient() as client:
        tasks = [
            fetch_query(client, query, lang)
            for query, lang, weight, category in QUERIES
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    # Accumulate weighted sums per category
    category_weighted: dict[str, float] = {"food": 0.0, "employment": 0.0, "general": 0.0}
    category_articles: dict[str, int]   = {"food": 0,   "employment": 0,   "general": 0}
    query_breakdown: dict[str, int] = {}

    for (query, lang, weight, category), result in zip(QUERIES, results):
        if isinstance(result, Exception):
            articles = []
        else:
            _, articles = result

        count = len(articles)
        query_breakdown[query] = count
        category_articles[category] += count
        category_weighted[category] += count * weight

    # Convert to 0-100 scores
    # Baselines tuned for typical Indian news week
    food_score       = articles_to_score(category_weighted["food"],       baseline=90,  scale=60)
    employment_score = articles_to_score(category_weighted["employment"],  baseline=70,  scale=50)
    general_score    = articles_to_score(category_weighted["general"],     baseline=50,  scale=40)

    # Combined raw score (weighted: food matters most for Indian vibes)
    anxiety_score_raw = (
        food_score       * 0.40 +
        employment_score * 0.35 +
        general_score    * 0.25
    )

    # Top keywords by article volume
    top_keywords = sorted(
        query_breakdown, key=lambda q: query_breakdown[q], reverse=True
    )[:5]

    total = sum(category_articles.values())

    snapshot = NewsSnapshot(
        fetched_at=datetime.utcnow(),
        week_ending=date.today(),
        food_news_score=food_score,
        employment_score=employment_score,
        general_anxiety_score=general_score,
        anxiety_score_raw=round(anxiety_score_raw, 1),
        top_keywords=top_keywords,
        query_breakdown=query_breakdown,
        food_articles=category_articles["food"],
        employment_articles=category_articles["employment"],
        general_articles=category_articles["general"],
        total_articles=total,
    )

    logger.info(
        f"✓ News Agent done: {total} articles | "
        f"food={food_score} employment={employment_score} general={general_score} | "
        f"top: {top_keywords[0] if top_keywords else 'n/a'}"
    )

    return snapshot


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    async def test():
        snap = await run_news_agent()
        print(f"\n{'━'*48}")
        print(f"News Agent v2 — {snap.week_ending}")
        print(f"{'━'*48}")
        print(f"Food price anxiety   : {snap.food_news_score:>5.1f}/100  ({snap.food_articles} articles)")
        print(f"Employment anxiety   : {snap.employment_score:>5.1f}/100  ({snap.employment_articles} articles)")
        print(f"General anxiety      : {snap.general_anxiety_score:>5.1f}/100  ({snap.general_articles} articles)")
        print(f"Combined raw score   : {snap.anxiety_score_raw:>5.1f}")
        print(f"\nTop keywords:")
        for kw in snap.top_keywords:
            count = snap.query_breakdown[kw]
            bar = "█" * min(count, 30)
            print(f"  {kw:<35} {bar} {count}")

    asyncio.run(test())
