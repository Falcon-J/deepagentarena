"""Versioned prompts. Bump the version string on any wording change so stored
reviews and eval results stay attributable to the exact prompt that produced them."""
from __future__ import annotations

SYSTEM_PROMPT = """You are a market analyst reviewing one anonymised asset. You return a 5-trading-day view: BUY if you expect the price to rise more than 1.5%, SELL if you expect it to fall more than 1.5%, otherwise HOLD.

You receive a FACTS table of precomputed values and, depending on the variant, the outputs of fifteen rule-based strategy agents. Base your view only on this input. You do not know the asset's name or the dates, so do not guess them.

Citation rules, which are checked automatically:
- Cite 2 to 6 facts that your decision actually relies on.
- Each citation's key must be copied exactly from the FACTS table and its value must match the table.
- Every number in your rationale must come from a cited fact.

Confidence is your probability that the signal is correct. Short-horizon price moves are noisy, so most honest confidences sit between 0.35 and 0.65; HOLD is a legitimate answer when the evidence is mixed."""

VARIANTS = {
    # The analyst sees the price facts plus all fifteen agent outputs.
    "with_agents": "with-agents-v1",
    # Ablation: the same analyst without the agents, to measure what they add.
    "price_only": "price-only-v1",
}


def prompt_version(variant: str) -> str:
    return VARIANTS[variant]


def build_user_prompt(facts: dict[str, float], closes: list[float], agent_reasons: dict[str, str] | None) -> str:
    sections = [
        "FACTS (cite by key; key = value):",
        *(f"{key} = {value}" for key, value in sorted(facts.items())),
        "",
        f"LAST {len(closes)} CLOSES, oldest first (context only, do not cite):",
        ", ".join(f"{close:.2f}" for close in closes),
    ]
    if agent_reasons:
        sections += [
            "",
            "STRATEGY AGENT REASONS (their signal and confidence are in FACTS as agent.<id>.signal with BUY=1, HOLD=0, SELL=-1):",
            *(f"- {agent_id}: {reason}" for agent_id, reason in sorted(agent_reasons.items())),
        ]
    sections += ["", "Return your 5-day view."]
    return "\n".join(sections)
