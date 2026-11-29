"""Core utilities for multi-module evaluation fixture."""

from typing import List


def compute_val(items: List[int]) -> int:
    """Return the sum of positive integers."""
    return sum(x for x in items if x > 0)


def paginate_items(items: List[str], page: int, page_size: int) -> List[str]:
    """Return a 1-indexed page slice of items."""
    if page < 1 or page_size < 1:
        return []
    start = (page - 1) * page_size
    end = start + page_size
    return items[start:end]


def build_summary(label: str, items: List[int]) -> str:
    total = compute_val(items)
    count = len([x for x in items if x > 0])
    return f"{label}: total={total}, count={count}"
