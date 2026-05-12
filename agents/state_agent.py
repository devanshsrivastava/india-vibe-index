"""
agents/state_agent.py
----------------------
State News Collector — runs once weekly as part of the pipeline.

Fetches Google News RSS for each state with a 3-second delay between
states to avoid rate limiting. Stores real per-state article counts
in the DB. The API then serves from DB instantly — no live fetches.

Strategy to avoid rate limiting:
  - One query per state (not 10 queries × 12 states = 120 calls)
  - 3 second delay between states
  - Single combined query covers food + employment + general
  - Runs once weekly — Google doesn't rate-limit weekly cadence

Total runtime: ~12 states × 3 queries × 3s delay ≈ 2-3 minutes
Runs in background after the main pipeline completes.
"""

import httpx
import feedparser
import asyncio
from datetime import datetime, timedelta, date
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import Column, Integer, String, Float, Date, DateTime
from sqlalchemy.orm import mapped_column, Mapped

from db.database import Base, AsyncSessionLocal, engine
import os

# ---------------------------------------------------------------------------
# DB table for state scores
# ---------------------------------------------------------------------------

class StateVibeDB(Base):
    """Weekly vibe score per state — computed from real news data."""
    __tablename__ = "state_vibe_scores"

    id:               Mapped[int]   = mapped_column(Integer, primary_key=True, autoincrement=True)
    week_ending:      Mapped[date]  = mapped_column(Date)
    state_slug:       Mapped[str]   = mapped_column(String(50))
    state_name:       Mapped[str]   = mapped_column(String(100))

    # Real article counts from Google News
    food_articles:       Mapped[int]   = mapped_column(Integer, default=0)
    employment_articles: Mapped[int]   = mapped_column(Integer, default=0)
    general_articles:    Mapped[int]   = mapped_column(Integer, default=0)

    # Computed scores (0-100)
    food_news_score:       Mapped[float] = mapped_column(Float)
    employment_score:      Mapped[float] = mapped_column(Float)
    general_anxiety_score: Mapped[float] = mapped_column(Float)
    vibe_score:            Mapped[float] = mapped_column(Float)
    vs_national:           Mapped[float] = mapped_column(Float)

    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# State query definitions — one focused query per category per state
# ---------------------------------------------------------------------------

STATES = {
    "maharashtra":   "Maharashtra",
    "karnataka":     "Karnataka",
    "delhi":         "Delhi",
    "tamil-nadu":    "Tamil Nadu",
    "uttar-pradesh": "Uttar Pradesh",
    "gujarat":       "Gujarat",
    "west-bengal":   "West Bengal",
    "rajasthan":     "Rajasthan",
    "telangana":     "Telangana",
    "kerala":        "Kerala",
    "punjab":        "Punjab",
    "haryana":       "Haryana",
}

# Three queries per state — food, employment, general
STATE_QUERY_TEMPLATES = [
    ("{state} food price vegetable",    "food",       1.4),
    ("{state} job loss unemployment",   "employment", 1.4),
    ("{state} economy inflation rent",  "general",    1.2),
]

GNEWS = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
LOOKBACK_DAYS = 7


# ---------------------------------------------------------------------------
# Fetch article count for one query
# ---------------------------------------------------------------------------

async def fetch_article_count(
    client: httpx.AsyncClient,
    query: str,
) -> int:
    """Fetch Google News RSS and count recent articles."""
    try:
        r = await client.get(
            GNEWS.format(query=query.replace(" ", "+")),
            timeout=15,
            follow_redirects=True,
            headers={"User-Agent": "IndiaVibeIndex/2.0 (weekly economic research)"},
        )
        if r.status_code != 200:
            return 0

        feed = await asyncio.to_thread(feedparser.parse, r.text)
        cutoff = datetime.utcnow() - timedelta(days=LOOKBACK_DAYS)

        return sum(
            1 for e in feed.entries
            if hasattr(e, "published_parsed")
            and e.published_parsed
            and datetime(*e.published_parsed[:6]) > cutoff
        )
    except Exception as e:
        logger.debug(f"Fetch failed for '{query}': {e}")
        return 0


# ---------------------------------------------------------------------------
# Score conversion
# ---------------------------------------------------------------------------

def articles_to_score(count: int, baseline: float, scale: float) -> float:
    """Convert article count to 0-100 score."""
    score = 50 + ((count - baseline) / scale * 25)
    return round(max(0.0, min(100.0, score)), 1)


# ---------------------------------------------------------------------------
# Fetch one state
# ---------------------------------------------------------------------------

async def fetch_state(
    client: httpx.AsyncClient,
    state_slug: str,
    state_name: str,
) -> dict:
    """
    Fetch all 3 queries for one state sequentially.
    Returns raw article counts per category.
    """
    counts = {"food": 0, "employment": 0, "general": 0}

    for template, category, _ in STATE_QUERY_TEMPLATES:
        query = template.format(state=state_name)
        count = await fetch_article_count(client, query)
        counts[category] = count
        logger.debug(f"  {state_name} | {category}: {count} articles")
        # Small delay between queries for same state
        await asyncio.sleep(1.0)

    return counts


# ---------------------------------------------------------------------------
# Save state score to DB
# ---------------------------------------------------------------------------

async def save_state_score(
    session: AsyncSession,
    state_slug: str,
    state_name: str,
    counts: dict,
    national_vibe: float,
    week_ending: date,
):
    """Compute scores from article counts and save to DB."""
    # Baselines for state-level queries (fewer articles than national)
    food_score = articles_to_score(counts["food"],       baseline=8,  scale=8)
    emp_score  = articles_to_score(counts["employment"], baseline=6,  scale=6)
    gen_score  = articles_to_score(counts["general"],    baseline=5,  scale=5)

    vibe_score  = round(food_score*0.35 + emp_score*0.35 + gen_score*0.30, 1)
    vs_national = round(vibe_score - national_vibe, 1)

    # Check if record already exists for this week
    from sqlalchemy import select, and_
    existing = await session.execute(
        select(StateVibeDB).where(
            and_(
                StateVibeDB.week_ending == week_ending,
                StateVibeDB.state_slug  == state_slug,
            )
        )
    )
    row = existing.scalar_one_or_none()

    if row:
        # Update existing
        row.food_articles        = counts["food"]
        row.employment_articles  = counts["employment"]
        row.general_articles     = counts["general"]
        row.food_news_score      = food_score
        row.employment_score     = emp_score
        row.general_anxiety_score= gen_score
        row.vibe_score           = vibe_score
        row.vs_national          = vs_national
        row.fetched_at           = datetime.utcnow()
    else:
        session.add(StateVibeDB(
            week_ending           = week_ending,
            state_slug            = state_slug,
            state_name            = state_name,
            food_articles         = counts["food"],
            employment_articles   = counts["employment"],
            general_articles      = counts["general"],
            food_news_score       = food_score,
            employment_score      = emp_score,
            general_anxiety_score = gen_score,
            vibe_score            = vibe_score,
            vs_national           = vs_national,
        ))

    await session.commit()
    logger.info(
        f"  ✓ {state_name}: vibe={vibe_score} "
        f"(food={food_score} employ={emp_score} gen={gen_score}) "
        f"| articles: {counts['food']}F {counts['employment']}E {counts['general']}G"
    )


# ---------------------------------------------------------------------------
# Main agent — runs after main pipeline
# ---------------------------------------------------------------------------

async def run_state_agent(
    national_vibe: float,
    week_ending: date | None = None,
) -> dict[str, dict]:
    """
    Fetch news for all states sequentially with delays.
    Stores results in DB. Returns summary dict.

    Args:
        national_vibe: All-India vibe score (from fusion agent)
        week_ending:   Week date (defaults to today)

    Total time: ~3-4 minutes for 12 states
    Designed to run after the main pipeline, not blocking it.
    """
    if week_ending is None:
        week_ending = date.today()

    logger.info(f"\n=== State Agent starting — {len(STATES)} states ===")
    logger.info("This runs after main pipeline — takes ~3 minutes")

    results = {}

    async with httpx.AsyncClient() as client:
        for i, (slug, name) in enumerate(STATES.items()):
            logger.info(f"[{i+1}/{len(STATES)}] Fetching {name}...")

            counts = await fetch_state(client, slug, name)

            async with AsyncSessionLocal() as session:
                await save_state_score(
                    session, slug, name,
                    counts, national_vibe, week_ending
                )

            results[slug] = counts

            # Polite delay between states — avoids rate limiting
            if i < len(STATES) - 1:
                logger.debug(f"  Waiting 3s before next state...")
                await asyncio.sleep(3.0)

    logger.info(f"✓ State Agent done — {len(results)} states processed")
    return results


# ---------------------------------------------------------------------------
# DB init for new table
# ---------------------------------------------------------------------------

async def init_state_db():
    """Create the state_vibe_scores table if it doesn't exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("✓ State DB table initialised")


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    async def test():
        await init_state_db()
        # Test with just 2 states
        test_states = {"karnataka": "Karnataka", "gujarat": "Gujarat"}

        async with httpx.AsyncClient() as client:
            for slug, name in test_states.items():
                print(f"\nFetching {name}...")
                counts = await fetch_state(client, slug, name)
                print(f"  Food: {counts['food']} articles")
                print(f"  Employment: {counts['employment']} articles")
                print(f"  General: {counts['general']} articles")

                food_score = articles_to_score(counts["food"],       8, 8)
                emp_score  = articles_to_score(counts["employment"], 6, 6)
                gen_score  = articles_to_score(counts["general"],    5, 5)
                vibe       = round(food_score*0.35 + emp_score*0.35 + gen_score*0.30, 1)
                print(f"  Vibe score: {vibe}")
                await asyncio.sleep(3)

    asyncio.run(test())
