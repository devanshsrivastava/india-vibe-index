"""
agents/narrator_agent.py
-------------------------
Agent 4: Narrator Agent — Weekly Brief Writer

What it does:
  - Takes the VibeScore from the Fusion Agent
  - Uses Groq Llama 3.3 70B (free tier) to write a plain-English brief
  - Output: headline + 3-4 sentence narrative + bullet tags
  - Saves WeeklyBrief to SQLite
  - This is the only agent where writing quality matters — hence 70B

The Narrator prompt is carefully engineered to:
  - Write like an economist who actually understands India
  - Lead with the delta (the gap between vibes and data)
  - Name specific commodities and signals (not generic statements)
  - Stay under 100 words for the body (readable on mobile)
  - Never sound like AI-generated text (no "It is important to note that...")
"""

import json
from datetime import date, datetime
from groq import Groq
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from models.schemas import VibeScore, WeeklyBrief
from db.database import WeeklyBriefDB
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NARRATOR_MODEL = os.getenv("GROQ_NARRATOR_MODEL", "llama-3.3-70b-versatile")


# ---------------------------------------------------------------------------
# Build narrator prompt
# ---------------------------------------------------------------------------

def build_narrator_prompt(
    score: VibeScore,
    top_news_keywords: list[str],
) -> tuple[str, str]:
    """
    Build the system + user prompt for the Narrator Agent.

    The system prompt encodes the voice and style we want.
    The user prompt injects the specific data for this week.
    """

    system_prompt = """You are the weekly narrator for the India Vibe Economy Index — 
a free, data-driven tracker of how Indians actually feel about the economy versus 
what the official data says.

Your writing style:
- Direct, human, like a smart journalist who reads Mint and follows mandi prices
- Lead with the most interesting number (usually the delta)
- Name specific things: tomato prices in Bengaluru mandis, not "food prices"  
- No bureaucratic language. No "it is pertinent to note". No AI filler.
- Under 90 words for the body paragraph
- Write for an educated Indian reader, 25-40 years old

Output ONLY valid JSON with this exact structure, no other text:
{
  "headline": "One punchy sentence, max 12 words",
  "body": "3-4 sentence narrative paragraph under 90 words",
  "top_drivers": ["tag 1", "tag 2", "tag 3", "tag 4"]
}

For top_drivers: short 3-5 word tags describing what drove the vibe this week.
Examples: "Tomato prices spiked 31%", "Delhi job anxiety elevated", "Nifty holding steady"
"""

    # Decide sentiment framing based on delta
    if score.delta < -20:
        framing = "People feel significantly worse than the data justifies."
    elif score.delta < -10:
        framing = "People feel somewhat worse than the data suggests."
    elif score.delta > 10:
        framing = "People feel more optimistic than the data warrants."
    else:
        framing = "Vibes and data are roughly aligned this week."

    user_prompt = f"""Week ending: {score.week_ending}

SCORES THIS WEEK:
- Vibe Score (how people feel): {score.vibe_score}/100
- Hard Data Score (what data says): {score.hard_data_score}/100  
- Delta (gap): {score.delta:+.1f} points
- Framing: {framing}

SIGNAL BREAKDOWN:
- Food price pain: {score.food_news_score}/100 (onion/tomato/dal prices)
- Reddit anxiety: {score.employment_score}/100 (r/india, r/personalfinanceindia)
- Search anxiety: {score.search_anxiety}/100 (Google Trends India)
- Fuel price pain: {score.general_anxiety_score}/100 (petrol/diesel)
- Market confidence: {score.market_confidence}/100 (Nifty 50 direction)

HARD DATA:
- CPI score: {score.cpi_score}/100 (100 = low inflation = good)
- Unemployment score: {score.unemployment_score}/100 (100 = low unemployment = good)
- Nifty score: {score.nifty_score}/100

TOP REDDIT KEYWORDS THIS WEEK: {", ".join(top_news_keywords[:5]) if top_news_keywords else "mehangai, petrol price"}
BIGGEST SIGNAL DRIVER: {score.biggest_driver}

Write the weekly brief now. Be specific about what moved."""

    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Call Groq 70B and parse response
# ---------------------------------------------------------------------------

def call_groq_narrator(score: VibeScore, top_news_keywords: list[str]) -> dict:
    """
    Call Groq Llama 3.3 70B for the weekly narrative.
    Returns parsed JSON dict with headline, body, top_drivers.

    Why 70B here vs 8B for Fusion?
      The Narrator needs to write naturally and concisely.
      8B models can compute numbers fine but produce stiff, AI-sounding prose.
      70B produces human-quality writing — this is user-facing content.
    """
    client = Groq(api_key=GROQ_API_KEY)
    system_prompt, user_prompt = build_narrator_prompt(score, top_news_keywords)

    logger.info(f"Calling Groq ({NARRATOR_MODEL}) for weekly narrative...")

    response = client.chat.completions.create(
        model=NARRATOR_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,   # Higher temp for narrative quality (vs 0.1 for scoring)
        max_tokens=400,
    )

    raw_json = response.choices[0].message.content
    logger.debug(f"Groq Narrator response: {raw_json}")

    return json.loads(raw_json)


# ---------------------------------------------------------------------------
# Save WeeklyBrief to SQLite
# ---------------------------------------------------------------------------

async def save_weekly_brief(session: AsyncSession, brief: WeeklyBrief):
    """Insert the WeeklyBrief into SQLite."""
    db_record = WeeklyBriefDB(
        week_ending=brief.week_ending,
        headline=brief.headline,
        body=brief.body,
        top_drivers=json.dumps(brief.top_drivers),
        vibe_score=brief.vibe_score,
        delta=brief.delta,
        generated_at=brief.generated_at,
    )
    session.add(db_record)
    await session.commit()
    logger.info(f"✓ Saved WeeklyBrief to DB: '{brief.headline}'")


# ---------------------------------------------------------------------------
# Main agent function
# ---------------------------------------------------------------------------

async def run_narrator_agent(
    session: AsyncSession,
    vibe_score: VibeScore,
    top_news_keywords: list[str] | None = None,
) -> WeeklyBrief:
    """
    Main entry point for the Narrator Agent.

    Steps:
      1. Build prompt with full VibeScore context
      2. Call Groq 70B for narrative generation
      3. Parse and validate response
      4. Save WeeklyBrief to SQLite
      5. Return WeeklyBrief for the API

    Args:
        session             : DB session
        vibe_score          : Output from Fusion Agent
        top_news_keywords : Top keywords from Reddit Agent (for specificity)
    """
    logger.info("=== Narrator Agent starting ===")

    if top_news_keywords is None:
        top_news_keywords = ["mehangai", "petrol price"]

    try:
        result = call_groq_narrator(vibe_score, top_news_keywords)
    except Exception as e:
        logger.error(f"Groq Narrator call failed: {e}")
        # Fallback: generate a simple templated brief
        delta_str = f"{abs(vibe_score.delta):.0f} points {'worse' if vibe_score.delta < 0 else 'better'}"
        result = {
            "headline": f"Indians feel {delta_str} than the data shows",
            "body": (
                f"This week's Vibe Score stands at {vibe_score.vibe_score:.0f} against "
                f"a Hard Data Score of {vibe_score.hard_data_score:.0f}, "
                f"leaving a delta of {vibe_score.delta:+.0f}. "
                f"The biggest driver was {vibe_score.biggest_driver.replace('_', ' ')}."
            ),
            "top_drivers": ["Data unavailable", "Check logs"],
        }

    brief = WeeklyBrief(
        week_ending=vibe_score.week_ending,
        vibe_score=vibe_score.vibe_score,
        hard_data_score=vibe_score.hard_data_score,
        delta=vibe_score.delta,
        headline=result.get("headline", ""),
        body=result.get("body", ""),
        top_drivers=result.get("top_drivers", []),
        generated_at=datetime.utcnow(),
    )

    await save_weekly_brief(session, brief)

    logger.info(
        f"✓ Narrator Agent done: '{brief.headline}' "
        f"({len(brief.body)} chars, {len(brief.top_drivers)} tags)"
    )

    return brief


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    from db.database import init_db, AsyncSessionLocal

    async def test():
        await init_db()

        mock_score = VibeScore(
            week_ending=date.today(),
            computed_at=datetime.utcnow(),
            food_price_pain=80.0,
            reddit_anxiety=74.0,
            search_anxiety=61.0,
            fuel_pain=44.0,
            market_confidence=58.0,
            cpi_score=65.0,
            unemployment_score=52.0,
            nifty_score=58.0,
            vibe_score=41.0,
            hard_data_score=68.0,
            delta=-27.0,
            biggest_driver="agmarknet",
        )

        async with AsyncSessionLocal() as session:
            brief = await run_narrator_agent(
                session,
                mock_score,
                top_news_keywords=["mehangai", "tomato price", "EMI nahi"],
            )
            print(f"\n--- Narrator Agent Test ---")
            print(f"Headline : {brief.headline}")
            print(f"Body     : {brief.body}")
            print(f"Drivers  : {brief.top_drivers}")

    asyncio.run(test())
