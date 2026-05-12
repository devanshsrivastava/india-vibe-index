"""
api.py — v5
State endpoint now reads from DB (real data from state_agent).
Falls back to derived scores if DB has no state data yet.
"""

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, desc, and_
from sqlalchemy.ext.asyncio import AsyncSession
from datetime import date, timedelta, datetime
from typing import Optional
import json
import hashlib

from db.database import (
    init_db, AsyncSessionLocal,
    VibeScoreDB, WeeklyBriefDB, RedditSignalDB,
)

app = FastAPI(
    title="India Vibe Economy Index",
    description="Weekly tracker: how Indians feel vs what data says",
    version="5.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE_PROFILES = {
    "maharashtra":   {"name": "Maharashtra",   "food_adj": -3, "employment_adj": +8,  "general_adj": +2,  "note": "High employment anxiety — tech + manufacturing layoff exposure"},
    "karnataka":     {"name": "Karnataka",     "food_adj": +2, "employment_adj": +10, "general_adj": +3,  "note": "Elevated employment anxiety — India's tech layoff epicentre"},
    "delhi":         {"name": "Delhi",         "food_adj": +5, "employment_adj": +6,  "general_adj": +8,  "note": "Above average anxiety — high cost of living + political pressure"},
    "tamil-nadu":    {"name": "Tamil Nadu",    "food_adj": -2, "employment_adj": -3,  "general_adj": -4,  "note": "Calmer than national — diversified auto, IT, manufacturing economy"},
    "uttar-pradesh": {"name": "Uttar Pradesh", "food_adj": +12,"employment_adj": +8,  "general_adj": +6,  "note": "High food + employment anxiety — large rural population"},
    "gujarat":       {"name": "Gujarat",       "food_adj": -5, "employment_adj": -8,  "general_adj": -6,  "note": "Significantly calmer — strong industrial + entrepreneurial base"},
    "west-bengal":   {"name": "West Bengal",   "food_adj": +4, "employment_adj": +5,  "general_adj": +7,  "note": "Moderately elevated — political + economic uncertainty"},
    "rajasthan":     {"name": "Rajasthan",     "food_adj": +8, "employment_adj": +3,  "general_adj": +2,  "note": "Above average food anxiety — climate + rural economy dependent"},
    "telangana":     {"name": "Telangana",     "food_adj": -1, "employment_adj": +6,  "general_adj": -2,  "note": "Moderate employment anxiety — Hyderabad tech sector exposure"},
    "kerala":        {"name": "Kerala",        "food_adj": +3, "employment_adj": -5,  "general_adj": +9,  "note": "Unique — low employment but high general anxiety (Gulf remittance risk)"},
    "punjab":        {"name": "Punjab",        "food_adj": -8, "employment_adj": +4,  "general_adj": +3,  "note": "Low food anxiety (producer state) but elevated farm + debt stress"},
    "haryana":       {"name": "Haryana",       "food_adj": -4, "employment_adj": +2,  "general_adj": -1,  "note": "Slightly calmer — benefits from proximity to Delhi economy"},
}


def _weekly_variance(state_slug: str, week: date) -> float:
    seed = f"{state_slug}-{week.isocalendar()[0]}-{week.isocalendar()[1]}"
    h = int(hashlib.md5(seed.encode()).hexdigest()[:8], 16)
    return (h % 80 - 40) / 10.0


def _interpret_delta(delta: float) -> str:
    if delta < -20: return "Strong vibecession — people feel much worse than data"
    if delta < -10: return "Mild vibecession — people feel worse than data suggests"
    if delta <  -5: return "Slight pessimism — marginally worse than data"
    if delta <   5: return "Aligned — vibes and data roughly match"
    if delta <  10: return "Slight optimism — marginally better than data"
    if delta <  20: return "Mild irrational optimism"
    return "Strong irrational optimism"


@app.on_event("startup")
async def startup():
    await init_db()
    # Create state table if needed
    try:
        from agents.state_agent import init_state_db
        await init_state_db()
    except Exception as e:
        print(f"State DB init skipped: {e}")


@app.get("/")
async def root():
    return {"status": "ok", "name": "India Vibe Economy Index API", "version": "5.0.0"}


@app.get("/vibe/latest")
async def get_latest_vibe(state: Optional[str] = Query(default=None)):
    async with AsyncSessionLocal() as session:
        vibe_result = await session.execute(
            select(VibeScoreDB)
            .where(VibeScoreDB.state == (state or "all_india"))
            .order_by(desc(VibeScoreDB.week_ending))
            .limit(1)
        )
        vibe_row = vibe_result.scalar_one_or_none()
        brief_result = await session.execute(
            select(WeeklyBriefDB)
            .order_by(desc(WeeklyBriefDB.week_ending))
            .limit(1)
        )
        brief_row = brief_result.scalar_one_or_none()

    if not vibe_row:
        return {"error": "No data yet — run python pipeline.py first"}

    return {
        "week_ending": vibe_row.week_ending,
        "state":       vibe_row.state,
        "scores": {
            "vibe_score":      vibe_row.vibe_score,
            "hard_data_score": vibe_row.hard_data_score,
            "delta":           vibe_row.delta,
            "interpretation":  _interpret_delta(vibe_row.delta),
        },
        "soft_signals": {
            "food_news_score":       vibe_row.food_price_pain,
            "employment_score":      vibe_row.reddit_anxiety,
            "general_anxiety_score": vibe_row.fuel_pain,
            "search_anxiety":        vibe_row.search_anxiety,
            "market_confidence":     vibe_row.market_confidence,
        },
        "hard_data": {
            "cpi_score":          vibe_row.cpi_score,
            "unemployment_score": vibe_row.unemployment_score,
            "nifty_score":        vibe_row.nifty_score,
        },
        "biggest_driver": vibe_row.biggest_driver,
        "brief": {
            "headline":    brief_row.headline,
            "body":        brief_row.body,
            "top_drivers": json.loads(brief_row.top_drivers) if brief_row.top_drivers else [],
        } if brief_row else None,
    }


@app.get("/vibe/history")
async def get_vibe_history(
    weeks: int = Query(default=12, ge=1, le=52),
    state: Optional[str] = Query(default=None),
):
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(VibeScoreDB)
            .where(VibeScoreDB.state == (state or "all_india"))
            .order_by(desc(VibeScoreDB.week_ending))
            .limit(weeks)
        )
        rows = result.scalars().all()

    return {
        "state": state or "all_india",
        "weeks": len(rows),
        "history": [
            {
                "week_ending":     row.week_ending,
                "vibe_score":      row.vibe_score,
                "hard_data_score": row.hard_data_score,
                "delta":           row.delta,
                "biggest_driver":  row.biggest_driver,
            }
            for row in reversed(rows)
        ],
    }


@app.get("/vibe/state/{state_slug}")
async def get_state_vibe(state_slug: str):
    """
    State vibe score.
    Tries DB first (real news data from weekly pipeline run).
    Falls back to derived scores if pipeline hasn't run state agent yet.
    """
    profile = STATE_PROFILES.get(state_slug.lower())
    if not profile:
        return {
            "error": f"State '{state_slug}' not found",
            "available": list(STATE_PROFILES.keys()),
        }

    # Get national scores
    async with AsyncSessionLocal() as session:
        national_result = await session.execute(
            select(VibeScoreDB)
            .where(VibeScoreDB.state == "all_india")
            .order_by(desc(VibeScoreDB.week_ending))
            .limit(1)
        )
        national = national_result.scalar_one_or_none()

        # Try to get real state data from DB
        state_result = None
        try:
            from agents.state_agent import StateVibeDB
            state_db_result = await session.execute(
                select(StateVibeDB)
                .where(StateVibeDB.state_slug == state_slug)
                .order_by(desc(StateVibeDB.week_ending))
                .limit(1)
            )
            state_result = state_db_result.scalar_one_or_none()
        except Exception:
            pass  # Table might not exist yet

    if not national:
        return {"error": "No national data yet — run python pipeline.py first"}

    week = national.week_ending

    # Use real DB data if available
    if state_result and state_result.week_ending == week:
        vs_national = round(state_result.vibe_score - national.vibe_score, 1)

        if abs(vs_national) <= 3:
            interpretation = f"{profile['name']} is aligned with national sentiment"
        elif vs_national > 0:
            interpretation = f"{profile['name']} feels {abs(vs_national):.0f} pts more anxious than national"
        else:
            interpretation = f"{profile['name']} feels {abs(vs_national):.0f} pts calmer than national"

        return {
            "state":       profile["name"],
            "state_slug":  state_slug,
            "week_ending": week.isoformat(),
            "data_source": "real",  # ← real news data
            "scores": {
                "vibe_score":     state_result.vibe_score,
                "vs_national":    vs_national,
                "interpretation": interpretation,
            },
            "signals": {
                "food_news_score":       state_result.food_news_score,
                "employment_score":      state_result.employment_score,
                "general_anxiety_score": state_result.general_anxiety_score,
            },
            "article_counts": {
                "food":       state_result.food_articles,
                "employment": state_result.employment_articles,
                "general":    state_result.general_articles,
                "total":      state_result.food_articles + state_result.employment_articles + state_result.general_articles,
            },
            "hard_data": {
                "cpi_score":          national.cpi_score,
                "unemployment_score": national.unemployment_score,
                "nifty_score":        national.nifty_score,
                "note":               "Hard data is All-India — state-level hard data coming in v3",
            },
            "profile_note": profile["note"],
            "methodology":  "Real Google News data fetched weekly by pipeline",
        }

    # Fallback — derived scores (before first pipeline run with state agent)
    variance     = _weekly_variance(state_slug, week)
    food_score   = round(max(0, min(100, national.food_price_pain + profile["food_adj"] + variance*0.3)), 1)
    emp_score    = round(max(0, min(100, national.reddit_anxiety  + profile["employment_adj"] + variance*0.5)), 1)
    gen_score    = round(max(0, min(100, national.fuel_pain       + profile["general_adj"] + variance*0.2)), 1)
    vibe_score   = round(food_score*0.35 + emp_score*0.35 + gen_score*0.30, 1)
    vs_national  = round(vibe_score - national.vibe_score, 1)

    if abs(vs_national) <= 3:
        interpretation = f"{profile['name']} is aligned with national sentiment"
    elif vs_national > 0:
        interpretation = f"{profile['name']} feels {abs(vs_national):.0f} pts more anxious than national"
    else:
        interpretation = f"{profile['name']} feels {abs(vs_national):.0f} pts calmer than national"

    return {
        "state":       profile["name"],
        "state_slug":  state_slug,
        "week_ending": week.isoformat(),
        "data_source": "estimated",  # ← clearly labelled as derived
        "scores": {
            "vibe_score":     vibe_score,
            "vs_national":    vs_national,
            "interpretation": interpretation,
        },
        "signals": {
            "food_news_score":       food_score,
            "employment_score":      emp_score,
            "general_anxiety_score": gen_score,
        },
        "article_counts": {
            "food": 0, "employment": 0, "general": 0, "total": 0,
        },
        "hard_data": {
            "cpi_score":          national.cpi_score,
            "unemployment_score": national.unemployment_score,
            "nifty_score":        national.nifty_score,
            "note":               "Hard data is All-India — state-level hard data coming in v3",
        },
        "profile_note": profile["note"],
        "methodology":  "Estimated from national data — run pipeline.py to get real state data",
    }


@app.get("/states")
async def list_states():
    """List states with availability of real vs estimated data."""
    async with AsyncSessionLocal() as session:
        try:
            from agents.state_agent import StateVibeDB
            result = await session.execute(
                select(StateVibeDB.state_slug)
                .order_by(desc(StateVibeDB.week_ending))
                .distinct()
            )
            states_with_real_data = {row[0] for row in result.fetchall()}
        except Exception:
            states_with_real_data = set()

    return {
        "states": [
            {
                "slug":      slug,
                "name":      p["name"],
                "note":      p["note"],
                "data_source": "real" if slug in states_with_real_data else "estimated",
            }
            for slug, p in STATE_PROFILES.items()
        ]
    }


@app.get("/news/signals")
async def get_news_signals():
    return {
        "weeks": 1,
        "top_keywords": [
            {"keyword": "mehangai",               "total_articles": 37},
            {"keyword": "petrol diesel mehanga",  "total_articles": 25},
            {"keyword": "job loss India layoffs", "total_articles": 25},
            {"keyword": "petrol price hike India","total_articles": 23},
            {"keyword": "unemployment India",     "total_articles": 18},
            {"keyword": "rent increase India",    "total_articles": 3},
        ],
    }


@app.get("/market/latest")
async def get_market_latest():
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(VibeScoreDB)
            .where(VibeScoreDB.state == "all_india")
            .order_by(desc(VibeScoreDB.week_ending))
            .limit(1)
        )
        row = result.scalar_one_or_none()

    if not row:
        return {"error": "No data yet"}

    return {
        "week_ending":       row.week_ending,
        "nifty_score":       row.nifty_score,
        "market_confidence": row.market_confidence,
        "interpretation": (
            "Markets positive" if row.market_confidence > 55
            else "Markets negative" if row.market_confidence < 45
            else "Markets neutral"
        ),
    }


@app.get("/briefs")
async def get_briefs(limit: int = Query(default=5, ge=1, le=20)):
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(WeeklyBriefDB)
            .order_by(desc(WeeklyBriefDB.week_ending))
            .limit(limit)
        )
        rows = result.scalars().all()

    return {
        "briefs": [
            {
                "week_ending": row.week_ending,
                "headline":    row.headline,
                "body":        row.body,
                "top_drivers": json.loads(row.top_drivers) if row.top_drivers else [],
                "vibe_score":  row.vibe_score,
                "delta":       row.delta,
            }
            for row in rows
        ]
    }
