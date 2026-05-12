"""
agents/pytrends_agent.py
-------------------------
Google Trends India — Search Anxiety Signal

What it does:
  - Fetches Google Trends interest scores for economic anxiety keywords
  - Tracks both Hindi and English search terms
  - Computes a weekly search anxiety score (0-100 normalised)
  - Returns a TrendsSnapshot for the Fusion Agent

Why this is powerful for India:
  - Google has ~95% search market share in India
  - Hindi search terms like "mehangai" reveal grassroots anxiety
    that no survey captures
  - State-level geo filtering (IN-MH, IN-KA) enables regional scores

Pytrends limitations to know:
  - Unofficial library — not an official Google API
  - Gets rate-limited if you hammer it (we batch carefully)
  - Returns relative scores (0-100 within the query set), not absolute counts
  - Sometimes returns empty results — we handle this gracefully

Strategy to avoid rate limits:
  - Batch all keywords in ONE request (not one per keyword)
  - Add delay between state-level calls
  - Treat failures as "neutral" (50) not as errors
"""

import asyncio
import time
from datetime import date, datetime, timedelta
from pytrends.request import TrendReq
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# All keywords fetched in ONE batch to minimise API calls
# Mixing Hindi and English in one batch = one rate-limit hit, not many
ANXIETY_KEYWORDS = [
    "mehangai",             # Inflation (Hindi) — most searched economic term
    "petrol price",         # Fuel anxiety — searched daily across India
    "tomato price",         # Food price — spikes go viral instantly
    "job vacancy",          # Employment anxiety
    "home loan EMI",        # Financial stress signal
]

# Timeframe — last 3 months gives enough context for z-score baseline
TIMEFRAME = "today 3-m"

# State geo codes for regional filtering (Pytrends format)
STATE_GEO_CODES = {
    "Maharashtra":  "IN-MH",
    "Karnataka":    "IN-KA",
    "Delhi":        "IN-DL",
    "Tamil Nadu":   "IN-TN",
    "Uttar Pradesh":"IN-UP",
    "Gujarat":      "IN-GJ",
    "West Bengal":  "IN-WB",
}


# ---------------------------------------------------------------------------
# Pydantic output model
# ---------------------------------------------------------------------------

class TrendsSnapshot(BaseModel):
    fetched_at: datetime
    keyword_scores: dict[str, float]     # {keyword: 0-100 interest score}
    avg_anxiety_score: float             # Weighted average across keywords
    top_keyword: str                     # Highest scoring keyword this week
    state_scores: dict[str, float]       # {state: avg score} — from regional calls
    week_ending: date


# ---------------------------------------------------------------------------
# Fetch national trends (one batch call)
# ---------------------------------------------------------------------------

def fetch_national_trends() -> dict[str, float]:
    # Disabled — Google rate limits Pytrends in production
    # Re-enable with a residential proxy or SerpAPI when ready
    logger.info("Pytrends disabled — returning neutral scores")
    return {kw: 50.0 for kw in ANXIETY_KEYWORDS}


# ---------------------------------------------------------------------------
# Fetch state-level trends (called per state with delay)
# ---------------------------------------------------------------------------

def fetch_state_trends(state: str, geo_code: str) -> float:
    """
    Fetch average anxiety score for one state.

    We use a single representative keyword ("mehangai") for state calls
    to minimise API hits — doing all 5 keywords × 7 states = 35 calls
    would get rate-limited immediately.

    Returns avg interest score (0-100) for the state.
    """
    try:
        pytrends = TrendReq(hl="hi-IN", tz=330, timeout=(10, 25))
        pytrends.build_payload(
            kw_list=["mehangai", "petrol price"],   # 2 keywords max for state calls
            timeframe="today 1-m",                  # Last month for state
            geo=geo_code,
        )

        df = pytrends.interest_over_time()

        if df is None or df.empty:
            return 50.0

        if "isPartial" in df.columns:
            df = df.drop(columns=["isPartial"])

        # Average across keywords and last 2 weeks
        recent = df.tail(2)
        avg = float(recent.values.mean())
        logger.debug(f"  {state} ({geo_code}): trends score = {avg:.1f}")
        return round(avg, 1)

    except Exception as e:
        logger.warning(f"Pytrends state fetch failed for {state}: {e}")
        return 50.0  # Neutral fallback — don't crash the pipeline


# ---------------------------------------------------------------------------
# Compute weighted anxiety score
# ---------------------------------------------------------------------------

def compute_search_anxiety_score(keyword_scores: dict[str, float]) -> float:
    """
    Compute a single weighted anxiety score from keyword interest scores.

    Weights reflect how strongly each keyword signals economic anxiety:
    - mehangai is the purest anxiety signal (people search it when worried)
    - job vacancy could mean optimism OR anxiety (lower weight)
    """
    weights = {
        "mehangai":     0.30,   # Strongest anxiety signal
        "petrol price": 0.25,   # High — fuel pain is daily
        "tomato price": 0.20,   # High — food price anxiety
        "home loan EMI":0.15,   # Financial stress
        "job vacancy":  0.10,   # Ambiguous signal — lowest weight
    }

    weighted_sum = sum(
        keyword_scores.get(kw, 50.0) * weight
        for kw, weight in weights.items()
    )
    return round(weighted_sum, 1)


# ---------------------------------------------------------------------------
# Main agent function
# ---------------------------------------------------------------------------

async def run_pytrends_agent(
    session: AsyncSession | None = None,
    fetch_states: bool = True,
) -> TrendsSnapshot:
    """
    Main entry point for the Pytrends agent.

    Steps:
      1. Fetch national keyword interest scores (one batch API call)
      2. Fetch state-level scores for regional dashboard (with delays)
      3. Compute weighted anxiety score
      4. Return TrendsSnapshot

    Args:
        session      : DB session (unused here — trends are ephemeral)
        fetch_states : If True, fetch per-state scores (slower, more API calls)
                       Set False during testing to avoid rate limits
    """
    logger.info("=== Pytrends Agent starting ===")

    # --- Step 1: National trends (run in thread — pytrends is sync) ---
    keyword_scores = await asyncio.to_thread(fetch_national_trends)

    # --- Step 2: State-level trends (with polite delays) ---
    state_scores: dict[str, float] = {}

    if fetch_states:
        for state, geo_code in STATE_GEO_CODES.items():
            score = await asyncio.to_thread(fetch_state_trends, state, geo_code)
            state_scores[state] = score
            # Polite delay between state calls — avoids rate limiting
            await asyncio.sleep(2.5)
    else:
        logger.info("Skipping state-level trends (fetch_states=False)")

    # --- Step 3: Compute composite score ---
    avg_score = compute_search_anxiety_score(keyword_scores)

    top_keyword = max(keyword_scores, key=lambda k: keyword_scores[k])

    snapshot = TrendsSnapshot(
        fetched_at=datetime.utcnow(),
        keyword_scores=keyword_scores,
        avg_anxiety_score=avg_score,
        top_keyword=top_keyword,
        state_scores=state_scores,
        week_ending=date.today(),
    )

    logger.info(
        f"✓ Pytrends Agent done: "
        f"avg_score={avg_score} | top={top_keyword} ({keyword_scores.get(top_keyword, 0):.0f})"
    )

    return snapshot


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    async def test():
        # fetch_states=False for quick test (avoids rate limits)
        snapshot = await run_pytrends_agent(fetch_states=False)
        print(f"\n--- Pytrends Agent Test ---")
        print(f"Avg anxiety score : {snapshot.avg_anxiety_score}")
        print(f"Top keyword       : {snapshot.top_keyword}")
        print(f"\nKeyword scores:")
        for kw, score in snapshot.keyword_scores.items():
            bar = "█" * int(score / 5)
            print(f"  {kw:<20} {bar} {score:.0f}")

    asyncio.run(test())
