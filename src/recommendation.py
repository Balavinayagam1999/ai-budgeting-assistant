
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

@dataclass
class CategoryRecommendation:
    """actual vs predicted, and suggested reduction."""

    category: str
    actual: float
    predicted: float
    reduction_dollars: float
    pct_over_predicted: float

    @property
    def label(self) -> str:
        return (
            "discretionary"
            if self.category == "discretionary_spending"
            else "essential"
            if self.category == "essential_spending"
            else self.category
        )


@dataclass
class RecommendationReport:
    """per-category rows and rollups + copyable text."""

    categories: dict[str, CategoryRecommendation] = field(default_factory=dict)
    total_reduction_dollars: float = 0.0
    headline: str = ""
    bullets: list[str] = field(default_factory=list)


def _to_float(value: Any) -> float:
    return float(value)


def _pct_over(actual: float, predicted: float) -> float:
    if predicted <= 0:
        return 0.0
    return round((actual - predicted) / predicted * 100.0, 1)


def build_report(
    user_row: Any,
    predicted_values: Mapping[str, float],
    *,
    overspending_flags: Mapping[str, bool] | None = None,
) -> RecommendationReport:
    """
    If ``overspending_flags`` is None, any category with actual > predicted gets a reduction recommendation.
    If flags exist, only flagged categories get a reduction recommendation
    """
    categories: dict[str, CategoryRecommendation] = {}
    bullets: list[str] = []
    total = 0.0

    for cat in sorted(predicted_values.keys()):
        actual = _to_float(user_row[cat])
        predicted = _to_float(predicted_values[cat])
        raw_gap = max(0.0, actual - predicted)
        pct = _pct_over(actual, predicted)

        if overspending_flags is None:
            should_trim = actual > predicted
        else:
            should_trim = bool(overspending_flags.get(cat, False)) and raw_gap > 0

        reduction = round(raw_gap, 2) if should_trim else 0.0
        categories[cat] = CategoryRecommendation(
            category=cat,
            actual=round(actual, 2),
            predicted=round(predicted, 2),
            reduction_dollars=reduction,
            pct_over_predicted=pct,
        )
        if reduction > 0:
            total += reduction
            bullets.append(
                f"Trim {categories[cat].label} by about ${reduction:,.2f} "
                f"({pct:+.1f}% vs people with similar income/savings profile)."
            )

    if total <= 0:
        headline = "Spending looks aligned with predicted levels for your profile."
    else:
        headline = (
            f"About ${total:,.2f}/month could be reallocated by trimming categories "
            "above typical levels for people with similar income/savings profile."
        )

    return RecommendationReport(
        categories=categories,
        total_reduction_dollars=round(total, 2),
        headline=headline,
        bullets=bullets,
    )


def generate_recommendations(
    user_row: Any,
    predicted_values: Mapping[str, float],
) -> dict[str, float]:
    report = build_report(user_row, predicted_values, overspending_flags=None)
    return {
        cat: rec.reduction_dollars
        for cat, rec in report.categories.items()
        if rec.reduction_dollars > 0
    }


def generate_recommendations_flagged(
    user_row: Any,
    predicted_values: Mapping[str, float],
    overspending_flags: Mapping[str, bool],
) -> dict[str, float]:
    """Reduction amounts only when overspending flags are true."""
    report = build_report(
        user_row,
        predicted_values,
        overspending_flags=overspending_flags,
    )
    return {
        cat: rec.reduction_dollars
        for cat, rec in report.categories.items()
        if rec.reduction_dollars > 0
    }


def ranked_categories(report: RecommendationReport) -> list[CategoryRecommendation]:
    active = [r for r in report.categories.values() if r.reduction_dollars > 0]
    return sorted(active, key=lambda r: r.reduction_dollars, reverse=True)
