"""
models/schemas.py — v3
Reddit removed. Agmarknet removed. News agent now provides 3 sub-scores.
"""
from pydantic import BaseModel, Field
from datetime import date, datetime
from typing import Optional


class NewsSnapshot(BaseModel):
    """Unified news sentiment — food + employment + general anxiety."""
    fetched_at: datetime
    week_ending: date
    food_news_score: float        # 0-100, food price anxiety from headlines
    employment_score: float       # 0-100, job market anxiety from headlines
    general_anxiety_score: float  # 0-100, broader economic worry
    anxiety_score_raw: float      # weighted composite
    top_keywords: list[str]
    query_breakdown: dict[str, int]
    food_articles: int
    employment_articles: int
    general_articles: int
    total_articles: int


class TrendsSnapshot(BaseModel):
    """Google Trends search anxiety — Hindi + English keywords."""
    fetched_at: datetime
    keyword_scores: dict[str, float]
    avg_anxiety_score: float
    top_keyword: str
    state_scores: dict[str, float]
    week_ending: date


class MarketSnapshot(BaseModel):
    """Nifty 50, Sensex, USD/INR weekly snapshot."""
    fetched_at: datetime
    week_ending: date
    nifty_current: float
    nifty_week_ago: float
    nifty_pct_change: float
    sensex_current: float
    sensex_pct_change: float
    usdinr_current: float
    usdinr_week_ago: float
    usdinr_pct_change: float
    market_confidence_score: float


class NormalisedSignal(BaseModel):
    source: str
    raw_value: float
    z_score: float
    normalised_score: float = Field(ge=0, le=100)
    week_ending: date


class VibeScore(BaseModel):
    week_ending: date
    computed_at: datetime

    # Soft signals — what people FEEL (all 0-100)
    food_news_score: float = Field(ge=0, le=100)      # food price headlines
    employment_score: float = Field(ge=0, le=100)     # job anxiety headlines
    general_anxiety_score: float = Field(ge=0, le=100)# general economic worry
    search_anxiety: float = Field(ge=0, le=100)       # pytrends
    market_confidence: float = Field(ge=0, le=100)    # nifty (inverted for vibe)

    # Hard data — what data SAYS (all 0-100)
    cpi_score: float = Field(ge=0, le=100)
    unemployment_score: float = Field(ge=0, le=100)
    nifty_score: float = Field(ge=0, le=100)

    # Composite
    vibe_score: float = Field(ge=0, le=100)
    hard_data_score: float = Field(ge=0, le=100)
    delta: float
    biggest_driver: str
    state: Optional[str] = None


class WeeklyBrief(BaseModel):
    week_ending: date
    vibe_score: float
    hard_data_score: float
    delta: float
    headline: str
    body: str
    top_drivers: list[str]
    generated_at: datetime
