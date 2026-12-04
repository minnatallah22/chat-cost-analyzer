# Chat Completion Token & Cost Analyzer

Python script that calls the OpenAI Chat Completion API and automatically
reports token usage and cost per request and per session (also logged to CSV).

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then put your real API key inside
python main.py
```

## How cost is calculated
cost = (prompt_tokens / 1M) * input_price + (completion_tokens / 1M) * output_price

Prices live in the `PRICING` dict in `main.py`; update them from the official pricing page.
