"""
agents/agmarknet_agent.py
-------------------------
Agent 1: Agmarknet Mandi Price Collector

What it does:
  - Fetches daily wholesale prices for key commodities from data.gov.in
  - Covers the commodities that matter most for Indian consumer sentiment:
    onion, tomato, potato, dal (tur), wheat, rice
  - Saves raw records to SQLite
  - Returns a MandiSnapshot with the avg modal price per commodity

Why data.gov.in instead of agmarknet.gov.in directly?
  data.gov.in exposes Agmarknet data via a clean REST API with proper
  pagination and JSON responses. The main agmarknet portal is form-based
  and requires Selenium to scrape — much more fragile.

API docs: https://data.gov.in/resource/current-daily-price-various-commodities
Free tier: 1000 requests/day with a free API key (register at data.gov.in)
"""

import httpx
import asyncio
from datetime import date, datetime, timedelta
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential
from sqlalchemy.ext.asyncio import AsyncSession

from models.schemas import MandiPrice, MandiSnapshot
from db.database import MandiPriceDB
import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATAGOV_API_KEY = os.getenv("DATAGOV_API_KEY")

# The data.gov.in resource ID for Agmarknet daily prices
AGMARKNET_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"
DATAGOV_BASE_URL = "https://api.data.gov.in/resource"

# Commodities we care about for the vibe index
# These are India's most politically sensitive food prices
TRACKED_COMMODITIES = [
    "Onion",
    "Tomato",
    "Potato",
    "Tur Dal (Arhar)",
    "Wheat",
    "Rice",
]

# States we track for regional filtering
TRACKED_STATES = [
    "Maharashtra",
    "Karnataka",
    "Delhi",
    "Tamil Nadu",
    "Uttar Pradesh",
    "Gujarat",
    "West Bengal",
]

# Weights for computing the food price pain score
# Onion and tomato carry more political weight in India
COMMODITY_WEIGHTS = {
    "Onion": 0.25,
    "Tomato": 0.25,
    "Potato": 0.15,
    "Tur Dal (Arhar)": 0.20,
    "Wheat": 0.10,
    "Rice": 0.05,
}


# ---------------------------------------------------------------------------
# API fetch with retry logic
# ---------------------------------------------------------------------------

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
async def fetch_commodity_prices(
    client: httpx.AsyncClient,
    commodity: str,
    target_date: date,
    limit: int = 100,
) -> list[dict]:
    """
    Fetch prices for one commodity from data.gov.in Agmarknet API.

    Returns raw list of price records (dicts) for the given date.
    Retries up to 3 times with exponential backoff — govt APIs are flaky.
    """
    params = {
        "api-key": DATAGOV_API_KEY,
        "format": "json",
        "limit": limit,
        "filters[Commodity]": commodity,
        "filters[Arrival_Date]": target_date.strftime("%d/%m/%Y"),
    }

    logger.info(f"Fetching {commodity} prices for {target_date}")

    response = await client.get(
        f"{DATAGOV_BASE_URL}/{AGMARKNET_RESOURCE_ID}",
        params=params,
        timeout=30.0,
    )
    response.raise_for_status()

    data = response.json()
    records = data.get("records", [])
    logger.info(f"  → Got {len(records)} records for {commodity}")
    return records


# ---------------------------------------------------------------------------
# Parse raw API record into MandiPrice model
# ---------------------------------------------------------------------------

def parse_mandi_record(raw: dict, commodity: str, target_date: date) -> MandiPrice | None:
    """
    Convert a raw data.gov.in API record into a validated MandiPrice.
    Returns None if the record is missing critical fields.

    Note: Agmarknet prices are in Rs/Quintal (1 quintal = 100 kg)
    """
    try:
        return MandiPrice(
            state=raw.get("State", "Unknown").strip(),
            district=raw.get("District", "Unknown").strip(),
            market=raw.get("Market", "Unknown").strip(),
            commodity=commodity,
            variety=raw.get("Variety", "").strip(),
            min_price_per_quintal=float(raw.get("Min_x0020_Price", 0)),
            max_price_per_quintal=float(raw.get("Max_x0020_Price", 0)),
            modal_price_per_quintal=float(raw.get("Modal_x0020_Price", 0)),
            reported_date=target_date,
        )
    except (ValueError, TypeError) as e:
        logger.warning(f"Skipping malformed record: {raw} — {e}")
        return None


# ---------------------------------------------------------------------------
# Save to SQLite
# ---------------------------------------------------------------------------

async def save_mandi_prices(session: AsyncSession, prices: list[MandiPrice]):
    """Bulk-insert validated MandiPrice records into SQLite."""
    db_records = [
        MandiPriceDB(
            state=p.state,
            district=p.district,
            market=p.market,
            commodity=p.commodity,
            variety=p.variety,
            min_price=p.min_price_per_quintal,
            max_price=p.max_price_per_quintal,
            modal_price=p.modal_price_per_quintal,
            modal_price_kg=p.modal_price_per_kg,
            reported_date=p.reported_date,
        )
        for p in prices
    ]
    session.add_all(db_records)
    await session.commit()
    logger.info(f"✓ Saved {len(db_records)} mandi records to DB")


# ---------------------------------------------------------------------------
# Compute food price pain score (0-100)
# ---------------------------------------------------------------------------

def compute_food_pain_score(snapshot: MandiSnapshot, historical_avg: dict[str, float]) -> float:
    """
    Compute a 0-100 food price pain score using z-score normalisation.

    Logic:
      - For each commodity, compare today's avg modal price to the
        52-week historical average
      - Weight by commodity importance (onion > wheat in political impact)
      - Map to 0-100 scale where 100 = maximum historical price pain

    Args:
        snapshot: Today's MandiSnapshot
        historical_avg: Dict of {commodity: avg_modal_price_per_kg} over 52 weeks

    Returns:
        float between 0 and 100
    """
    # Group today's records by commodity and get avg modal price per kg
    commodity_today: dict[str, list[float]] = {}
    for record in snapshot.records:
        commodity_today.setdefault(record.commodity, []).append(record.modal_price_per_kg)

    today_avg = {
        commodity: sum(prices) / len(prices)
        for commodity, prices in commodity_today.items()
        if prices
    }

    # Compute weighted deviation from historical average
    weighted_deviation = 0.0
    total_weight = 0.0

    for commodity, weight in COMMODITY_WEIGHTS.items():
        if commodity not in today_avg or commodity not in historical_avg:
            continue

        hist = historical_avg[commodity]
        if hist == 0:
            continue

        # Percentage deviation from historical average
        deviation = (today_avg[commodity] - hist) / hist * 100
        weighted_deviation += deviation * weight
        total_weight += weight

    if total_weight == 0:
        return 50.0  # Neutral if no data

    avg_deviation = weighted_deviation / total_weight

    # Map deviation to 0-100 scale
    # -30% below avg → score ~10 (cheap, no pain)
    # At historical avg  → score ~50 (neutral)
    # +30% above avg → score ~90 (high pain)
    score = 50 + (avg_deviation * 1.33)
    return max(0.0, min(100.0, round(score, 1)))


# ---------------------------------------------------------------------------
# Main agent function — this is what LangGraph calls
# ---------------------------------------------------------------------------

async def run_agmarknet_agent(
    session: AsyncSession,
    target_date: date | None = None,
    historical_avg: dict[str, float] | None = None,
) -> MandiSnapshot:
    """
    Main entry point for the Agmarknet agent.

    Steps:
      1. Fetch prices for all tracked commodities in parallel
      2. Parse and validate each record
      3. Save to SQLite
      4. Compute aggregate snapshot with avg modal price
      5. Return MandiSnapshot for the Fusion Agent

    Args:
        session: SQLAlchemy async session
        target_date: Date to fetch (defaults to yesterday — govt data has 1-day lag)
        historical_avg: 52-week avg prices per commodity for z-score normalisation
    """
    if target_date is None:
        # Agmarknet data has a 1-day lag — fetch yesterday's data
        target_date = date.today() - timedelta(days=1)

    logger.info(f"=== Agmarknet Agent starting for {target_date} ===")

    all_prices: list[MandiPrice] = []

    async with httpx.AsyncClient() as client:
        # Fetch all commodities in parallel — this is the "fan-out" pattern
        tasks = [
            fetch_commodity_prices(client, commodity, target_date)
            for commodity in TRACKED_COMMODITIES
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for commodity, result in zip(TRACKED_COMMODITIES, results):
            if isinstance(result, Exception):
                logger.error(f"Failed to fetch {commodity}: {result}")
                continue

            for raw_record in result:
                parsed = parse_mandi_record(raw_record, commodity, target_date)
                if parsed:
                    all_prices.append(parsed)

    if not all_prices:
        logger.warning("No mandi prices fetched — API may be down or date has no data")
        # Return empty snapshot rather than crashing the pipeline
        return MandiSnapshot(
            fetched_at=datetime.utcnow(),
            commodity="all",
            records=[],
            total_markets=0,
            avg_modal_price_per_kg=0.0,
        )

    # Save to DB
    await save_mandi_prices(session, all_prices)

    # Compute overall avg modal price per kg
    all_modal_prices = [p.modal_price_per_kg for p in all_prices if p.modal_price_per_kg > 0]
    avg_modal = round(sum(all_modal_prices) / len(all_modal_prices), 2) if all_modal_prices else 0.0

    snapshot = MandiSnapshot(
        fetched_at=datetime.utcnow(),
        commodity="all",
        records=all_prices,
        total_markets=len(set(p.market for p in all_prices)),
        avg_modal_price_per_kg=avg_modal,
    )

    logger.info(
        f"✓ Agmarknet Agent done: {len(all_prices)} records, "
        f"{snapshot.total_markets} markets, avg ₹{avg_modal}/kg"
    )

    return snapshot


# ---------------------------------------------------------------------------
# Quick test — run this file directly to verify the agent works
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    from db.database import init_db, AsyncSessionLocal

    async def test():
        await init_db()
        async with AsyncSessionLocal() as session:
            snapshot = await run_agmarknet_agent(session)
            print(f"\n--- Agmarknet Agent Test ---")
            print(f"Records fetched : {len(snapshot.records)}")
            print(f"Markets covered : {snapshot.total_markets}")
            print(f"Avg modal price : ₹{snapshot.avg_modal_price_per_kg}/kg")

            # Show sample prices per commodity
            commodity_prices: dict[str, list[float]] = {}
            for r in snapshot.records:
                commodity_prices.setdefault(r.commodity, []).append(r.modal_price_per_kg)

            print("\nSample avg prices today:")
            for commodity, prices in commodity_prices.items():
                avg = round(sum(prices) / len(prices), 2)
                print(f"  {commodity}: ₹{avg}/kg")

    asyncio.run(test())
