# India Vibe Economy Index 🇮🇳

A free, automated multi-agent system tracking how Indians feel about 
the economy vs what official data actually says — the "vibecession delta".

## What it does
- Fetches Google News India (Hindi + English) for economic anxiety signals
- Tracks Nifty 50, Sensex, USD/INR weekly performance  
- Computes a weekly Vibe Score vs Hard Data Score
- Writes a plain-English brief using Groq Llama 3.3 70B
- Shows state-level scores for 12 Indian states

## Stack
| Layer | Tech | Cost |
|-------|------|------|
| News signals | Google News RSS | Free |
| Market data | yfinance (Nifty/Sensex) | Free |
| AI scoring | Groq Llama 3.1 8B | Free |
| AI narration | Groq Llama 3.3 70B | Free |
| Storage | SQLite | Free |
| API | FastAPI | Free |
| **Total** | | **₹0/week** |

## Setup
```bash
git clone https://github.com/YOURUSERNAME/india-vibe-index
cd india-vibe-index
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add your Groq + data.gov.in keys
python pipeline.py    # run the weekly pipeline
uvicorn api:app --reload --port 8000  # start the API
```

## API endpoints
- `GET /vibe/latest` — current vibe score + brief
- `GET /vibe/history` — 12-week trend
- `GET /vibe/state/{state}` — state-level score
- `GET /briefs` — past weekly briefs

## Agents
- **News Agent** — Google News RSS, Hindi + English, 3 sub-scores
- **Nifty Agent** — Market confidence via yfinance
- **Pytrends Agent** — Search anxiety (best-effort)
- **Fusion Agent** — Groq 8B computes weighted scores
- **Narrator Agent** — Groq 70B writes the weekly brief
- **State Agent** — 12 state scores from real news data
