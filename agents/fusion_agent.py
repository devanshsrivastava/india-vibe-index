"""
agents/fusion_agent.py — v3
-----------------------------
Agmarknet removed. Uses 3 news sub-scores instead.
Groq Llama 3.1 8B computes weighted Vibe Score.
"""

import json
from datetime import date, datetime
from groq import Groq
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import ValidationError

from models.schemas import (
    NewsSnapshot,
    TrendsSnapshot,
    MarketSnapshot,
    NormalisedSignal,
    VibeScore,
)
from db.database import VibeScoreDB
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FUSION_MODEL = os.getenv("GROQ_FUSION_MODEL", "llama-3.1-8b-instant")


def build_fusion_prompt(signals: list[NormalisedSignal], week_ending: date) -> tuple[str, str]:
    signal_data = {s.source: s.normalised_score for s in signals}

    system_prompt = """You are the Fusion Agent for the India Vibe Economy Index.

Given normalised signals (0-100, higher = more anxiety/stress):

Vibe Score (soft signals — what people FEEL):
  vibe_score = (
    food_news_score      * 0.30 +
    employment_score     * 0.25 +
    general_anxiety_score* 0.20 +
    search_anxiety       * 0.15 +
    market_confidence    * 0.10
  )

Note: market_confidence is INVERTED before use —
  high market confidence = lower vibe anxiety, so:
  market_contribution = (100 - market_confidence) * 0.10

Hard Data Score (what data SAYS, higher = economy doing better):
  hard_data_score = (
    cpi_score          * 0.35 +
    unemployment_score * 0.35 +
    nifty_score        * 0.30
  )

Delta = vibe_score - hard_data_score
  Negative = people feel WORSE than data justifies (vibecession)
  Positive = irrational optimism

biggest_driver = signal deviating MOST from 50.

Output ONLY valid JSON, no other text:
{
  "vibe_score": float,
  "hard_data_score": float,
  "delta": float,
  "food_news_score": float,
  "employment_score": float,
  "general_anxiety_score": float,
  "search_anxiety": float,
  "market_confidence": float,
  "cpi_score": float,
  "unemployment_score": float,
  "nifty_score": float,
  "biggest_driver": string
}"""

    user_prompt = f"""Week ending: {week_ending}

Normalised signals (0-100):
{json.dumps(signal_data, indent=2)}

Missing signals default to 50.0 (neutral).
Compute all values to 1 decimal place. Return JSON now."""

    return system_prompt, user_prompt


def call_groq_fusion(signals: list[NormalisedSignal], week_ending: date) -> dict:
    client = Groq(api_key=GROQ_API_KEY)
    system_prompt, user_prompt = build_fusion_prompt(signals, week_ending)

    logger.info(f"Calling Groq ({FUSION_MODEL}) for Fusion...")

    response = client.chat.completions.create(
        model=FUSION_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
        max_tokens=500,
    )
    return json.loads(response.choices[0].message.content)


async def save_vibe_score(session: AsyncSession, score: VibeScore):
    db_record = VibeScoreDB(
        week_ending=score.week_ending,
        state=score.state or "all_india",
        food_price_pain=score.food_news_score,
        reddit_anxiety=score.employment_score,
        search_anxiety=score.search_anxiety,
        fuel_pain=score.general_anxiety_score,
        market_confidence=score.market_confidence,
        cpi_score=score.cpi_score,
        unemployment_score=score.unemployment_score,
        nifty_score=score.nifty_score,
        vibe_score=score.vibe_score,
        hard_data_score=score.hard_data_score,
        delta=score.delta,
        biggest_driver=score.biggest_driver,
    )
    session.add(db_record)
    await session.commit()
    logger.info(f"✓ VibeScore saved: vibe={score.vibe_score} delta={score.delta}")


async def run_fusion_agent(
    session: AsyncSession,
    news_snapshot: NewsSnapshot,
    trends_snapshot: TrendsSnapshot,
    market_snapshot: MarketSnapshot,
    historical_baselines: dict,
    week_ending: date | None = None,
) -> VibeScore:

    if week_ending is None:
        week_ending = date.today()

    logger.info("=== Fusion Agent v3 starting ===")

    hb = historical_baselines

    # Use news sub-scores directly (already 0-100)
    food_score       = news_snapshot.food_news_score       if news_snapshot else 50.0
    employment_score = news_snapshot.employment_score      if news_snapshot else 50.0
    general_score    = news_snapshot.general_anxiety_score if news_snapshot else 50.0

    # Pytrends search anxiety
    search_norm = (
        trends_snapshot.avg_anxiety_score
        if trends_snapshot and trends_snapshot.avg_anxiety_score > 0
        else hb.get("search_anxiety", 50.0)
    )

    # Nifty market confidence
    nifty_norm = (
        market_snapshot.market_confidence_score
        if market_snapshot and market_snapshot.market_confidence_score > 0
        else hb.get("nifty_score", 55.0)
    )

    # Hard data placeholders
    cpi_norm   = hb.get("cpi_score", 62.0)
    unemp_norm = hb.get("unemployment_score", 50.0)

    normalised_signals = [
        NormalisedSignal(source="food_news_score",       raw_value=food_score,       z_score=0, normalised_score=food_score,       week_ending=week_ending),
        NormalisedSignal(source="employment_score",      raw_value=employment_score, z_score=0, normalised_score=employment_score, week_ending=week_ending),
        NormalisedSignal(source="general_anxiety_score", raw_value=general_score,    z_score=0, normalised_score=general_score,    week_ending=week_ending),
        NormalisedSignal(source="search_anxiety",        raw_value=search_norm,      z_score=0, normalised_score=search_norm,      week_ending=week_ending),
        NormalisedSignal(source="market_confidence",     raw_value=nifty_norm,       z_score=0, normalised_score=nifty_norm,       week_ending=week_ending),
        NormalisedSignal(source="cpi_score",             raw_value=cpi_norm,         z_score=0, normalised_score=cpi_norm,         week_ending=week_ending),
        NormalisedSignal(source="unemployment_score",    raw_value=unemp_norm,       z_score=0, normalised_score=unemp_norm,       week_ending=week_ending),
        NormalisedSignal(source="nifty_score",           raw_value=nifty_norm,       z_score=0, normalised_score=nifty_norm,       week_ending=week_ending),
    ]

    # Call Groq
    try:
        result = call_groq_fusion(normalised_signals, week_ending)
    except Exception as e:
        logger.error(f"Groq Fusion failed: {e} — manual fallback")
        mc_inverted = 100 - nifty_norm
        vs = round(food_score*0.30 + employment_score*0.25 + general_score*0.20 + search_norm*0.15 + mc_inverted*0.10, 1)
        hs = round(cpi_norm*0.35 + unemp_norm*0.35 + nifty_norm*0.30, 1)
        result = {
            "food_news_score": food_score, "employment_score": employment_score,
            "general_anxiety_score": general_score, "search_anxiety": search_norm,
            "market_confidence": nifty_norm, "cpi_score": cpi_norm,
            "unemployment_score": unemp_norm, "nifty_score": nifty_norm,
            "vibe_score": vs, "hard_data_score": hs,
            "delta": round(vs - hs, 1), "biggest_driver": "food_news_score",
        }

    try:
        vibe_score = VibeScore(week_ending=week_ending, computed_at=datetime.utcnow(), **result)
    except ValidationError as e:
        logger.error(f"VibeScore validation failed: {e}")
        raise

    await save_vibe_score(session, vibe_score)

    logger.info(
        f"✓ Fusion done: vibe={vibe_score.vibe_score} | "
        f"hard={vibe_score.hard_data_score} | delta={vibe_score.delta} | "
        f"driver={vibe_score.biggest_driver}"
    )
    return vibe_score


if __name__ == "__main__":
    import asyncio
    from db.database import init_db, AsyncSessionLocal

    async def test():
        await init_db()
        mock_news = NewsSnapshot(
            fetched_at=datetime.utcnow(), week_ending=date.today(),
            food_news_score=68.0, employment_score=72.0,
            general_anxiety_score=61.0, anxiety_score_raw=67.5,
            top_keywords=["mehangai", "onion price rise India"],
            query_breakdown={"mehangai": 37, "onion price rise India": 12},
            food_articles=89, employment_articles=67,
            general_articles=34, total_articles=190,
        )
        mock_trends = TrendsSnapshot(
            fetched_at=datetime.utcnow(), keyword_scores={},
            avg_anxiety_score=55.0, top_keyword="mehangai",
            state_scores={}, week_ending=date.today(),
        )
        mock_market = MarketSnapshot(
            fetched_at=datetime.utcnow(), week_ending=date.today(),
            nifty_current=24176.0, nifty_week_ago=24300.0, nifty_pct_change=-0.6,
            sensex_current=77328.0, sensex_pct_change=-0.7,
            usdinr_current=94.37, usdinr_week_ago=94.28, usdinr_pct_change=0.1,
            market_confidence_score=44.9,
        )
        baselines = {"cpi_score": 62.0, "unemployment_score": 50.0, "nifty_score": 55.0, "search_anxiety": 50.0}

        async with AsyncSessionLocal() as session:
            score = await run_fusion_agent(session, mock_news, mock_trends, mock_market, baselines)
            print(f"\n--- Fusion Agent v3 Test ---")
            print(f"Vibe Score      : {score.vibe_score}")
            print(f"Hard Data Score : {score.hard_data_score}")
            print(f"Delta           : {score.delta}")
            print(f"Biggest driver  : {score.biggest_driver}")

    asyncio.run(test())
