from core import build_summary, compute_val, paginate_items
from service import list_page, render_report


def test_compute_val():
    assert compute_val([1, -2, 3, 0, 4]) == 8


def test_paginate_items():
    data = ["a", "b", "c", "d", "e"]
    assert paginate_items(data, 1, 2) == ["a", "b"]
    assert paginate_items(data, 2, 2) == ["c", "d"]
    assert paginate_items(data, 3, 2) == ["e"]


def test_service_helpers():
    assert render_report("Sales", [10, -5, 5]) == "Sales: total=15, count=2 (raw_total=15)"
    assert list_page(["x", "y", "z"], 2, 2) == "z"
    assert "total=3" in build_summary("Demo", [1, 2])
