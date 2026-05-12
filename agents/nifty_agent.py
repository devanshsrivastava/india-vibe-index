"""
agents/nifty_agent.py
----------------------
Market Confidence Signal — Nifty 50, Sensex, USD/INR

What it does:
  - Fetches Nifty 50 and Sensex weekly performance via yfinance
  - Fetches USD/INR exchange rate (weaker rupee = imported inflation anxiety)
  - Computes a market confidence score (0-100)
  - High score = market doing well = hard data looks good
  - This feeds the Hard Data layer of the Fusion Agent

Why market data matters for the Vibe Index:
  - Nifty direction is a leading indicator of economic confidence
  - FII (foreign investor) flows show in USD/INR — rupee weakness
    directly causes imported inflation (oil, electronics, pharma)
  - When market is up but vibes are down = clearest vibecession signal

API: yfinance — completely free, no API key, no rate limits for daily use.

Tickers used:
  ^NSEI  = Nifty 50
  ^BSESN = BSE Sensex
  USDINR=X = USD to INR exchange rate
"""

import asyncio
import yfinance as yf
from datetime import datetime, date, timedelta
from loguru import logger
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession


# ---------------------------------------------------------------------------
# Pydantic output model
# ---------------------------------------------------------------------------

class MarketSnapshot(BaseModel):
    fetched_at: datetime
    week_ending: date

    # Raw values
    nifty_current: float
    nifty_week_ago: float
    nifty_pct_change: float          # Positive = up = good for confidence

    sensex_current: float
    sensex_pct_change: float

    usdinr_current: float            # Higher = weaker rupee = bad
    usdinr_week_ago: float
    usdinr_pct_change: float

    # Computed score (0-100, higher = more market confidence)
    market_confidence_score: float


# ---------------------------------------------------------------------------
# Fetch market data (synchronous — yfinance is sync)
# ---------------------------------------------------------------------------

def fetch_market_data() -> dict:
    """
    Fetch Nifty, Sensex, and USD/INR using fast_info.
    fast_info gives lastPrice + previousClose directly — no history() needed.
    """
    tickers = {
        "nifty":  "^NSEI",
        "sensex": "^BSESN",
        "usdinr": "USDINR=X",
    }

    results = {}

    for name, ticker_symbol in tickers.items():
        try:
            ticker = yf.Ticker(ticker_symbol)
            info = ticker.fast_info

            current   = float(info["lastPrice"])
            week_ago  = float(info["regularMarketPreviousClose"])
            pct_change = round(((current - week_ago) / week_ago) * 100, 2)

            results[name] = {
                "current":    round(current, 2),
                "week_ago":   round(week_ago, 2),
                "pct_change": pct_change,
            }

            logger.info(
                f"  {ticker_symbol}: {current:.2f} "
                f"({'▲' if pct_change >= 0 else '▼'}{abs(pct_change):.1f}%)"
            )

        except Exception as e:
            logger.warning(f"yfinance fetch failed for {ticker_symbol}: {e}")
            results[name] = {"current": 0.0, "week_ago": 0.0, "pct_change": 0.0}

    return results


# ---------------------------------------------------------------------------
# Compute market confidence score (0-100)
# ---------------------------------------------------------------------------

def compute_market_confidence(data: dict) -> float:
    """
    Convert raw market data into a 0-100 confidence score.

    Logic:
      - Nifty weekly return:  +2% → adds ~20 pts, -2% → subtracts ~20 pts
      - Sensex weekly return: similar, lower weight
      - USD/INR change:       rupee weakening is bad → subtracts points
                              (inverted: rupee strengthening = good)

    Starts at 50 (neutral) and moves based on weekly performance.
    Clamped to 0-100.
    """
    score = 50.0  # Start neutral

    # Nifty contribution (weight: 0.45)
    nifty_change = data.get("nifty", {}).get("pct_change", 0.0)
    score += nifty_change * 0.45 * 10   # +1% Nifty → +4.5 score pts

    # Sensex contribution (weight: 0.30)
    sensex_change = data.get("sensex", {}).get("pct_change", 0.0)
    score += sensex_change * 0.30 * 10

    # USD/INR contribution (weight: 0.25, inverted)
    # Rupee depreciating (USDINR going UP) = bad for consumers
    usdinr_change = data.get("usdinr", {}).get("pct_change", 0.0)
    score -= usdinr_change * 0.25 * 10  # Rupee weakens 1% → -2.5 score pts

    return round(max(0.0, min(100.0, score)), 1)


# ---------------------------------------------------------------------------
# Main agent function
# ---------------------------------------------------------------------------

async def run_nifty_agent(session: AsyncSession | None = None) -> MarketSnapshot:
    """
    Main entry point for the Nifty/Market agent.

    Steps:
      1. Fetch Nifty 50, Sensex, USD/INR via yfinance (in thread pool)
      2. Compute market confidence score
      3. Return MarketSnapshot for Fusion Agent

    No DB writes — market data is recomputed fresh each run.
    """
    logger.info("=== Nifty/Market Agent starting ===")

    # Run synchronous yfinance in thread pool
    data = await asyncio.to_thread(fetch_market_data)

    confidence_score = compute_market_confidence(data)

    snapshot = MarketSnapshot(
        fetched_at=datetime.utcnow(),
        week_ending=date.today(),

        nifty_current=data.get("nifty", {}).get("current", 0.0),
        nifty_week_ago=data.get("nifty", {}).get("week_ago", 0.0),
        nifty_pct_change=data.get("nifty", {}).get("pct_change", 0.0),

        sensex_current=data.get("sensex", {}).get("current", 0.0),
        sensex_pct_change=data.get("sensex", {}).get("pct_change", 0.0),

        usdinr_current=data.get("usdinr", {}).get("current", 0.0),
        usdinr_week_ago=data.get("usdinr", {}).get("week_ago", 0.0),
        usdinr_pct_change=data.get("usdinr", {}).get("pct_change", 0.0),

        market_confidence_score=confidence_score,
    )

    direction = "▲" if snapshot.nifty_pct_change >= 0 else "▼"
    logger.info(
        f"✓ Nifty Agent done: "
        f"Nifty {snapshot.nifty_current:.0f} ({direction}{abs(snapshot.nifty_pct_change):.1f}%) | "
        f"₹/$ {snapshot.usdinr_current:.2f} | "
        f"confidence={confidence_score}"
    )

    return snapshot


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    async def test():
        snapshot = await run_nifty_agent()
        print(f"\n--- Nifty Agent Test ---")
        print(f"Nifty 50         : {snapshot.nifty_current:,.0f} ({snapshot.nifty_pct_change:+.1f}% WoW)")
        print(f"Sensex           : {snapshot.sensex_current:,.0f} ({snapshot.sensex_pct_change:+.1f}% WoW)")
        print(f"USD/INR          : {snapshot.usdinr_current:.2f} ({snapshot.usdinr_pct_change:+.2f}% WoW)")
        print(f"Confidence score : {snapshot.market_confidence_score}/100")

    asyncio.run(test())
