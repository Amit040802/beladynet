"""Optional natural-language explanation of the DSE result by Claude.

Off by default and never a source of any reported number: ``beladynet explore`` only calls it
when ``BELADYNET_LLM_EXPLAIN=1`` and Anthropic credentials are available (``ant auth login``
or ``ANTHROPIC_API_KEY``). Needs the optional ``anthropic`` package (``pip install
beladynet[llm]``). Everything else in the project runs fully offline.
"""

from __future__ import annotations

import json

MODEL = "claude-opus-5-5"
SYSTEM = (
    "You are a computer-architecture reviewer. Explain cache design-space-exploration results "
    "to a hardware engineer. Use only the numbers in the JSON you are given and never invent "
    "new ones. Answer in at most 200 words of plain prose."
)
KEYS = (
    "area_budget_kb",
    "default_config",
    "optimum",
    "agent",
    "random_search",
    "surrogate_only",
    "surrogate",
    "efficiency",
)


def explain_dse(summary: dict) -> str | None:
    """Returns a short explanation of ``results/dse_summary.json``, or None if unavailable."""
    try:
        import anthropic
    except ImportError:
        print(
            "BELADYNET_LLM_EXPLAIN=1 but the 'anthropic' package is not installed "
            "(pip install 'beladynet[llm]')"
        )
        return None

    payload = {k: summary[k] for k in KEYS if k in summary}
    prompt = (
        "Explain which cache design wins under the area budget and why, what the latency/area "
        "trade-off along the Pareto front looks like, and how the surrogate-guided agent "
        "compares with random search.\n\n" + json.dumps(payload, indent=2, default=float)
    )
    client = anthropic.Anthropic()
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # re-run on a fallback model if the request is declined
            output_config={"effort": "low"},
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.AuthenticationError:
        print("LLM explanation skipped: no valid Anthropic credentials (ant auth login).")
        return None
    except anthropic.APIStatusError as e:
        print(f"LLM explanation skipped: API error {e.status_code}: {e.message}")
        return None
    except anthropic.APIConnectionError:
        print("LLM explanation skipped: network error.")
        return None
    if response.stop_reason == "refusal":
        print("LLM explanation skipped: request declined.")
        return None
    return "".join(b.text for b in response.content if b.type == "text").strip() or None
