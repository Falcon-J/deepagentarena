"""Mechanical hallucination check for analyst citations."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.analyst.schema import AnalystOutput

ABS_TOLERANCE = 0.011  # facts are shown to 4 dp; allow the model to round to 2 dp
REL_TOLERANCE = 0.005
MIN_CITATIONS = 2


@dataclass(frozen=True)
class GroundingReport:
    total: int
    grounded: int
    unknown_keys: list[str] = field(default_factory=list)
    wrong_values: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        return self.grounded / self.total if self.total else 0.0

    @property
    def fully_grounded(self) -> bool:
        return self.total >= MIN_CITATIONS and self.grounded == self.total

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "grounded": self.grounded,
            "score": round(self.score, 4),
            "fully_grounded": self.fully_grounded,
            "unknown_keys": self.unknown_keys,
            "wrong_values": self.wrong_values,
        }


def _matches(expected: float, cited: float) -> bool:
    difference = abs(expected - cited)
    return difference <= ABS_TOLERANCE or difference <= abs(expected) * REL_TOLERANCE


def check_grounding(output: AnalystOutput, facts: dict[str, float]) -> GroundingReport:
    unknown: list[str] = []
    wrong: list[str] = []
    grounded = 0
    for citation in output.citations:
        if citation.key not in facts:
            unknown.append(citation.key)
        elif not _matches(facts[citation.key], citation.value):
            wrong.append(f"{citation.key}: cited {citation.value}, actual {facts[citation.key]}")
        else:
            grounded += 1
    return GroundingReport(len(output.citations), grounded, unknown, wrong)
