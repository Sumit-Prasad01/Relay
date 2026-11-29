"""Service layer consuming core helpers."""

from typing import List
from core import build_summary, compute_val, paginate_items


def render_report(title: str, numbers: List[int]) -> str:
    total = compute_val(numbers)
    header = build_summary(title, numbers)
    return f"{header} (raw_total={total})"


def list_page(records: List[str], page: int, page_size: int = 2) -> str:
    chunk = paginate_items(records, page, page_size)
    return ", ".join(chunk)
