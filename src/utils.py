"""Utility helpers for formatting PKR prices and saving/loading JSON files."""

import json
from pathlib import Path


def format_pkr(amount: float) -> str:
    """Format a numeric PKR price nicely (e.g., 'PKR 3,450,000')."""
    if amount is None:
        return "N/A"
    return f"PKR {round(float(amount)):,}"


def format_pkr_lacs_crores(amount: float) -> str:
    """Convert PKR amount into Pakistani Lac / Crore shorthand."""
    value = float(amount)
    if value >= 10_000_000:
        return f"{value / 10_000_000:.2f} Crore"
    if value >= 100_000:
        return f"{value / 100_000:.2f} Lac"
    return format_pkr(value)


def save_json(data: dict, filepath: str | Path) -> None:
    """Save a dictionary as a readable JSON file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str | Path) -> dict:
    """Load a JSON file into a Python dictionary."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
