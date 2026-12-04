"""
Chat Completion API caller with automated token & cost analysis.
"""
import csv
import os
import sys
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI

try:
    import tiktoken
except ImportError:
    tiktoken = None

# ---- Pricing (USD per 1M tokens). Update from the official pricing page. ----
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}

DEFAULT_MODEL = "gpt-4o-mini"
LOG_FILE = "usage_log.csv"


def estimate_tokens(text: str, model: str) -> int:
    """Estimate prompt tokens locally before calling the API."""
    if tiktoken is None:
        return len(text) // 4  # rough fallback
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("o200k_base")
    return len(enc.encode(text))


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price = PRICING[model]
    return (prompt_tokens / 1_000_000) * price["input"] + (
        completion_tokens / 1_000_000
    ) * price["output"]


def log_to_csv(row: dict) -> None:
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def ask(client: OpenAI, prompt: str, model: str, totals: dict) -> None:
    est = estimate_tokens(prompt, model)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )

    answer = response.choices[0].message.content
    usage = response.usage
    cost = calculate_cost(model, usage.prompt_tokens, usage.completion_tokens)

    totals["prompt"] += usage.prompt_tokens
    totals["completion"] += usage.completion_tokens
    totals["cost"] += cost

    print("\n--- Answer ---")
    print(answer)
    print("\n--- Token & Cost Analysis ---")
    print(f"Model              : {model}")
    print(f"Estimated prompt   : {est} tokens (tiktoken)")
    print(f"Prompt tokens      : {usage.prompt_tokens}")
    print(f"Completion tokens  : {usage.completion_tokens}")
    print(f"Total tokens       : {usage.total_tokens}")
    print(f"Cost of this call  : ${cost:.6f}")

    log_to_csv(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "cost_usd": round(cost, 6),
        }
    )


def main() -> None:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("OPENAI_API_KEY not found. Add it to your .env file.")

    model = os.getenv("MODEL", DEFAULT_MODEL)
    if model not in PRICING:
        sys.exit(f"Model '{model}' not in PRICING. Add it first.")

    client = OpenAI(api_key=api_key)
    totals = {"prompt": 0, "completion": 0, "cost": 0.0}

    print("Type your prompt (or 'exit' to quit).")
    while True:
        prompt = input("\nYou: ").strip()
        if prompt.lower() in {"exit", "quit", "q"}:
            break
        if not prompt:
            continue
        try:
            ask(client, prompt, model, totals)
        except Exception as e:
            print(f"API error: {e}")

    print("\n=== Session Summary ===")
    print(f"Total prompt tokens     : {totals['prompt']}")
    print(f"Total completion tokens : {totals['completion']}")
    print(f"Total cost              : ${totals['cost']:.6f}")
    print(f"Log saved to {LOG_FILE}")


if __name__ == "__main__":
    main()
