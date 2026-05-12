"""
pipeline.py — v4
State agent now runs after main pipeline weekly.
Real state news data stored in DB.
"""

import asyncio
from datetime import date, datetime
from typing import TypedDict, Optional
from loguru import logger
from langgraph.graph import StateGraph, END

from db.database import init_db, AsyncSessionLocal
from models.schemas import NewsSnapshot, TrendsSnapshot, MarketSnapshot, VibeScore, WeeklyBrief
from agents.news_agent import run_news_agent
from agents.pytrends_agent import run_pytrends_agent
from agents.nifty_agent import run_nifty_agent
from agents.fusion_agent import run_fusion_agent
from agents.narrator_agent import run_narrator_agent


class PipelineState(TypedDict):
    run_date: date
    historical_baselines: dict
    news_snapshot:   Optional[NewsSnapshot]
    trends_snapshot: Optional[TrendsSnapshot]
    market_snapshot: Optional[MarketSnapshot]
    vibe_score:      Optional[VibeScore]
    weekly_brief:    Optional[WeeklyBrief]
    errors: list[str]


async def collectors_node(state: PipelineState) -> PipelineState:
    logger.info("▶ Node: parallel collectors (news + pytrends + nifty)")

    async def safe_news():
        try:
            return await run_news_agent()
        except Exception as e:
            state["errors"].append(f"news: {e}")
            return NewsSnapshot(
                fetched_at=datetime.utcnow(), week_ending=state["run_date"],
                food_news_score=50.0, employment_score=50.0,
                general_anxiety_score=50.0, anxiety_score_raw=50.0,
                top_keywords=[], query_breakdown={},
                food_articles=0, employment_articles=0,
                general_articles=0, total_articles=0,
            )

    async def safe_pytrends():
        try:
            return await run_pytrends_agent(fetch_states=False)
        except Exception as e:
            state["errors"].append(f"pytrends: {e}")
            return TrendsSnapshot(
                fetched_at=datetime.utcnow(), keyword_scores={},
                avg_anxiety_score=50.0, top_keyword="n/a",
                state_scores={}, week_ending=state["run_date"],
            )

    async def safe_nifty():
        try:
            return await run_nifty_agent()
        except Exception as e:
            state["errors"].append(f"nifty: {e}")
            return MarketSnapshot(
                fetched_at=datetime.utcnow(), week_ending=state["run_date"],
                nifty_current=0.0, nifty_week_ago=0.0, nifty_pct_change=0.0,
                sensex_current=0.0, sensex_pct_change=0.0,
                usdinr_current=0.0, usdinr_week_ago=0.0, usdinr_pct_change=0.0,
                market_confidence_score=50.0,
            )

    news, trends, market = await asyncio.gather(
        safe_news(), safe_pytrends(), safe_nifty()
    )
    state["news_snapshot"]   = news
    state["trends_snapshot"] = trends
    state["market_snapshot"] = market

    logger.info(
        f"  news={news.total_articles} articles "
        f"(food={news.food_articles} employ={news.employment_articles} gen={news.general_articles}) | "
        f"nifty={market.nifty_current:.0f} | trends={trends.avg_anxiety_score:.1f}"
    )
    return state


async def fusion_node(state: PipelineState) -> PipelineState:
    logger.info("▶ Node: fusion_agent")
    try:
        async with AsyncSessionLocal() as session:
            score = await run_fusion_agent(
                session,
                news_snapshot=state["news_snapshot"],
                trends_snapshot=state["trends_snapshot"],
                market_snapshot=state["market_snapshot"],
                historical_baselines=state["historical_baselines"],
                week_ending=state["run_date"],
            )
        state["vibe_score"] = score
    except Exception as e:
        logger.error(f"Fusion failed: {e}")
        state["errors"].append(f"fusion: {e}")
        state["vibe_score"] = None
    return state


async def narrator_node(state: PipelineState) -> PipelineState:
    logger.info("▶ Node: narrator_agent")
    if not state["vibe_score"]:
        return state
    try:
        top_keywords = state["news_snapshot"].top_keywords if state["news_snapshot"] else []
        async with AsyncSessionLocal() as session:
            brief = await run_narrator_agent(
                session,
                vibe_score=state["vibe_score"],
                top_news_keywords=top_keywords,
            )
        state["weekly_brief"] = brief
    except Exception as e:
        logger.error(f"Narrator failed: {e}")
        state["errors"].append(f"narrator: {e}")
    return state


def build_pipeline():
    graph = StateGraph(PipelineState)
    graph.add_node("collectors", collectors_node)
    graph.add_node("fusion",     fusion_node)
    graph.add_node("narrator",   narrator_node)
    graph.set_entry_point("collectors")
    graph.add_edge("collectors", "fusion")
    graph.add_edge("fusion",     "narrator")
    graph.add_edge("narrator",   END)
    return graph.compile()


async def run_state_agent_background(national_vibe: float, run_date: date):
    """Run state agent after main pipeline — non-blocking."""
    try:
        from agents.state_agent import run_state_agent, init_state_db
        await init_state_db()
        logger.info(f"\n{'─'*52}")
        logger.info("Starting state agent — fetching 12 states...")
        logger.info("Takes ~3 minutes. Main pipeline already complete.")
        logger.info(f"{'─'*52}")
        await run_state_agent(national_vibe, run_date)
        logger.info("✓ State agent complete — all states updated in DB")
    except Exception as e:
        logger.error(f"State agent failed (non-critical): {e}")


async def run_weekly_pipeline(
    historical_baselines=None,
    run_date=None,
    run_state_agent=True,  # Set False to skip state collection
) -> dict:
    if historical_baselines is None:
        historical_baselines = {
            "cpi_score":         62.0,
            "unemployment_score":50.0,
            "nifty_score":       55.0,
            "search_anxiety":    50.0,
        }
    if run_date is None:
        run_date = date.today()

    initial_state: PipelineState = {
        "run_date":             run_date,
        "historical_baselines": historical_baselines,
        "news_snapshot":        None,
        "trends_snapshot":      None,
        "market_snapshot":      None,
        "vibe_score":           None,
        "weekly_brief":         None,
        "errors":               [],
    }

    logger.info(f"\n{'='*52}")
    logger.info(f"India Vibe Economy Index v4 — {run_date}")
    logger.info(f"Agents: News · Pytrends · Nifty → Fusion → Narrator")
    logger.info(f"{'='*52}\n")

    pipeline = build_pipeline()
    final = await pipeline.ainvoke(initial_state)

    if final["vibe_score"]:
        vs = final["vibe_score"]
        logger.info(f"\nVibe={vs.vibe_score} | Hard={vs.hard_data_score} | Delta={vs.delta:+.1f} | Driver={vs.biggest_driver}")

    if final["errors"]:
        logger.warning(f"Non-critical errors: {final['errors']}")

    # Run state agent after main pipeline completes
    if run_state_agent and final["vibe_score"]:
        await run_state_agent_background(
            final["vibe_score"].vibe_score,
            run_date,
        )

    return {
        "vibe_score":   final["vibe_score"],
        "weekly_brief": final["weekly_brief"],
        "errors":       final["errors"],
    }


if __name__ == "__main__":
    async def main():
        await init_db()
        result = await run_weekly_pipeline()

        if result["weekly_brief"]:
            b  = result["weekly_brief"]
            vs = result["vibe_score"]
            print(f"\n{'━'*52}")
            print(f"INDIA VIBE ECONOMY INDEX — {b.week_ending}")
            print(f"{'━'*52}")
            print(f"{b.headline}")
            print(f"\n{b.body}")
            print(f"\n{' · '.join(b.top_drivers)}")
            print(f"{'━'*52}")
            print(f"Vibe {b.vibe_score:.0f}  |  Hard {vs.hard_data_score:.0f}  |  Delta {b.delta:+.0f}")

    asyncio.run(main())
