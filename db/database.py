"""
db/database.py
--------------
SQLite database setup using SQLAlchemy async.
Zero config — the .db file is created automatically on first run.

Tables:
  - mandi_prices     : raw Agmarknet price records (daily)
  - reddit_signals   : Reddit anxiety scores (weekly)
  - vibe_scores      : computed Vibe Score per week per state
  - weekly_briefs    : Narrator Agent output (weekly plain-English brief)
"""

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import DeclarativeBase, mapped_column, Mapped
from sqlalchemy import String, Float, Date, DateTime, Integer, Text
from sqlalchemy.ext.asyncio import async_sessionmaker
from datetime import date, datetime
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./vibe_index.db")

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class MandiPriceDB(Base):
    """Raw mandi price record — one row per commodity per market per day."""
    __tablename__ = "mandi_prices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    state: Mapped[str] = mapped_column(String(50))
    district: Mapped[str] = mapped_column(String(100))
    market: Mapped[str] = mapped_column(String(100))
    commodity: Mapped[str] = mapped_column(String(50))
    variety: Mapped[str] = mapped_column(String(50))
    min_price: Mapped[float] = mapped_column(Float)
    max_price: Mapped[float] = mapped_column(Float)
    modal_price: Mapped[float] = mapped_column(Float)    # Price per quintal
    modal_price_kg: Mapped[float] = mapped_column(Float) # Price per kg (÷100)
    reported_date: Mapped[date] = mapped_column(Date)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class RedditSignalDB(Base):
    """Weekly Reddit anxiety signal — one row per keyword per week."""
    __tablename__ = "reddit_signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    week_ending: Mapped[date] = mapped_column(Date)
    subreddit: Mapped[str] = mapped_column(String(100))
    keyword: Mapped[str] = mapped_column(String(100))
    post_count: Mapped[int] = mapped_column(Integer)
    avg_upvotes: Mapped[float] = mapped_column(Float)
    anxiety_score_raw: Mapped[float] = mapped_column(Float)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class VibeScoreDB(Base):
    """Computed vibe score — one row per week (optionally per state)."""
    __tablename__ = "vibe_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    week_ending: Mapped[date] = mapped_column(Date)
    state: Mapped[str] = mapped_column(String(50), default="all_india")

    # Soft signal scores (0-100)
    food_price_pain: Mapped[float] = mapped_column(Float)
    reddit_anxiety: Mapped[float] = mapped_column(Float)
    search_anxiety: Mapped[float] = mapped_column(Float)
    fuel_pain: Mapped[float] = mapped_column(Float)
    market_confidence: Mapped[float] = mapped_column(Float)

    # Hard data scores (0-100)
    cpi_score: Mapped[float] = mapped_column(Float)
    unemployment_score: Mapped[float] = mapped_column(Float)
    nifty_score: Mapped[float] = mapped_column(Float)

    # Composite
    vibe_score: Mapped[float] = mapped_column(Float)
    hard_data_score: Mapped[float] = mapped_column(Float)
    delta: Mapped[float] = mapped_column(Float)
    biggest_driver: Mapped[str] = mapped_column(String(100))
    computed_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class WeeklyBriefDB(Base):
    """Narrator Agent output — weekly plain-English brief."""
    __tablename__ = "weekly_briefs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    week_ending: Mapped[date] = mapped_column(Date)
    headline: Mapped[str] = mapped_column(String(200))
    body: Mapped[str] = mapped_column(Text)
    top_drivers: Mapped[str] = mapped_column(Text)   # JSON list stored as string
    vibe_score: Mapped[float] = mapped_column(Float)
    delta: Mapped[float] = mapped_column(Float)
    generated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


async def init_db():
    """Create all tables on first run. Safe to call multiple times."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("✓ Database initialised")


async def get_session() -> AsyncSession:
    """Dependency for FastAPI and agents to get a DB session."""
    async with AsyncSessionLocal() as session:
        yield session
