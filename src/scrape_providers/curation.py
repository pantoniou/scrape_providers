"""Curated model allowlist to cut catalog noise.

Providers expose dozens to hundreds of models (old generations, size variants,
previews). The CLI's ``--curated`` flag filters each provider down to the ids
listed here: the current flagship/latest models only, plus a hand-picked set of
the latest open-source flagships from OpenRouter (GLM, Qwen, Llama, Mistral,
Kimi).

This is an explicit, manually maintained list — bump the ids when a new
generation ships. Ids that aren't present in a live scrape are simply skipped.

The built-in defaults below can be overridden persistently by a config file
(``--set-curated``); :func:`load_curated` returns the config if present, else the
defaults. The config path is ``$SCRAPE_PROVIDERS_CURATED`` or
``$XDG_CONFIG_HOME/scrape-providers/curated.yaml``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

from .models import Provider

# Provider name -> curated model ids (as they appear after each scraper's
# normalization, i.e. OpenAI/DeepSeek ids have the OpenRouter prefix stripped,
# OpenRouter open-source ids keep their vendor prefix).
DEFAULT_CURATED: dict[str, list[str]] = {
    "anthropic": [
        "claude-fable-5-1",
        "claude-haiku-5-5",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
    ],
    "deepseek": [
        "deepseek-flash",
        "deepseek-v4-pro",
    ],
    # Fireworks ids are full resource paths; the routers (-fast/-turbo speed
    # tiers) are left out since they carry no published pricing.
    "fireworks": [
        "accounts/fireworks/models/deepseek-v4p1-flash",
        "accounts/fireworks/models/ember-1",
        "accounts/fireworks/models/glm-5p3",
        "accounts/fireworks/models/glm-5p3-flash",
        "accounts/fireworks/models/gpt-oss-120b",
        "accounts/fireworks/models/inkling",
        "accounts/fireworks/models/kimi-k3",
        "accounts/fireworks/models/kimi-k3p1-pro",
        "accounts/fireworks/models/minimax-m3",
        "accounts/fireworks/models/minimax-m3p1-flash",
        "accounts/fireworks/models/nemotron-3-ultra-nvfp4",
        "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b",
        "accounts/fireworks/models/qwen3-embedding-8b",
        "accounts/fireworks/models/qwen3p8-2p4t-a95b",
        "accounts/fireworks/models/qwen3p8-max",
        "accounts/fireworks/models/qwen3-reranker-8b",
        "accounts/fireworks/routers/glm-5p3-fast",
        "accounts/fireworks/routers/kimi-k3-fast",
    ],
    "google": [
        "gemini-3.8-flash",
        "gemini-4-argon",
        "gemini-4-neon",
        "gemma-4-26b-a4b-it",
        "gemma-4-26b-a4b-it:free",
        "gemma-4-31b-it",
        "gemma-4-31b-it:free",
    ],
    "meta": [
        "muse-spark-1.3",
        "muse-spark-1.3-contributor",
        "muse-wonder-1.0",
    ],
    "nvidia": [
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "z-ai/glm-5.3-flash",
    ],
    "openai": [
        "gpt-5.4-mini",
        "gpt-6.1-terra",
        "gpt-6.1-sol",
        "gpt-6-astra",
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gpt-6-luna",
        "gpt-oss-120b",
        "gpt-oss-20b",
    ],
    "opencode": [
        "big-pickle",
        "claude-fable-5-1",
        "claude-haiku-5-5",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "deepseek-v4-pro",
        "gemini-3.8-flash",
        "glm-5.3",
        "glm-5.3-flash",
        "gpt-6.1-sol",
        "gpt-6-astra",
        "gpt-6-luna",
        "gpt-6-sol",
        "grok-4.7",
        "kimi-k3",
        "mimo-v2.6-flash-free",
        "minimax-m3",
        "mistral-large-4",
        "muse-spark-1.3",
        "nemotron-3.5-lightning-free",
        "qwen3.8-flash",
        "qwen3.8-max",
    ],
    # Latest flagships routed via OpenRouter, open- and closed-weight alike:
    # OpenRouter is a real second (or third) route to the same model, with its
    # own pricing, so the models curated under their native providers above are
    # listed here too. Among the open-weight families the truly open variants are
    # picked (Qwen's -max / Mistral's -large tiers are closed).
    "openrouter": [
        "anthropic/claude-fable-5.1",
        "anthropic/claude-fable-5.2",
        "~anthropic/claude-fable-latest",
        "anthropic/claude-haiku-5.5",
        "~anthropic/claude-haiku-latest",
        "anthropic/claude-opus-5.5",
        "~anthropic/claude-opus-latest",
        "anthropic/claude-sonnet-5.5",
        "~anthropic/claude-sonnet-latest",
        "baidu/ernie-5.5-flash-preview:free",
        "bytedance-seed/seed-2-1-turbo",
        "cognitivecomputations/dolphin-mistral-24b-venice-edition",
        "cohere/command-a",
        "deepseek/deepseek-v4-flash",
        "~deepseek/deepseek-flash-latest",
        "deepseek/deepseek-v4.1-flash",
        "deepseek/deepseek-v4.1-flash-1017",
        "deepseek/deepseek-v4-pro",
        "~deepseek/deepseek-pro-latest",
        "dots-studio/dots-3-note-preview:free",
        "fireworks/ember-1",
        "google/gemini-3.8-flash",
        "~google/gemini-flash-latest",
        "google/gemini-4-argon",
        "google/gemini-4-carbon",
        "google/gemini-4-hydrogen",
        "google/gemini-4-neon",
        "google/gemma-4-31b-it",
        "google/gemma-4-31b-it:free",
        "gryphe/mythomax-l2-13b",
        "inclusionai/ling-3.1-flash",
        "inclusionai/ling-3.2-flash:free",
        "inference-net/schematron-v2-turbo",
        "liquid/lfm-2.5-24b-a2b",
        "meituan/longcat-2.0",
        "meta/muse-ember",
        "meta/muse-spark-1.3",
        "meta/muse-spark-1.3-contributor",
        "microsoft/phi-4",
        "minimax/minimax-m3",
        "minimax/minimax-m3.1-flash",
        "mistralai/mistral-large-4-0",
        "moonshotai/kimi-k3",
        "moonshotai/kimi-k3.1-pro",
        "~moonshotai/kimi-latest",
        "nvidia/nemotron-3.5-content-safety",
        "nvidia/nemotron-3.5-lightning",
        "nvidia/nemotron-3.5-lightning:free",
        "openai/gpt-6.1-sol",
        "openai/gpt-6.2-astra",
        "openai/gpt-6.2-astra-pro",
        "openai/gpt-6.2-sol",
        "openai/gpt-6-astra",
        "openai/gpt-6-luna",
        "openai/gpt-6-sol",
        "~openai/gpt-astra-latest",
        "~openai/gpt-luna-latest",
        "~openai/gpt-sol-latest",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-120b:batch",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-20b:batch",
        "openai/gpt-oss-safeguard-20b",
        "openrouter/free",
        "particle-ai/particle-1",
        "particle-ai/particle-1:free",
        "prism-ml/ternary-bonsai-2-27b",
        "qwen/qwen3.8-2.4t-a95b",
        "qwen/qwen3.8-27b",
        "qwen/qwen3.8-flash",
        "qwen/qwen4-max",
        "ricursiveai/ripple-65b-preview",
        "stepfun/step-5-preview",
        "tencent/hy3",
        "tencent/hy4",
        "tencent/hy4-flash",
        "thinkingmachines/inkling",
        "thinkingmachines/inkling-small",
        "thinkingmachines/inkling-2-small",
        "thinkingmachines/inkling-2-small:free",
        "x-ai/grok-4.7",
        "~x-ai/grok-latest",
        "xiaomi/mimo-v2.6-flash",
        "xiaomi/mimo-v2.6-pro",
        "z-ai/glm-5.3",
        "z-ai/glm-5.3-flash",
        "~z-ai/glm-flash-latest",
        "~z-ai/glm-latest",
        # Decision models (capability `decisions`, served on /api/alpha/
        # decisions): the latest of each family, and the rolling aliases.
        "cloudflare/clef",
        "cloudflare/clef-flash",
        "cloudflare/clef-omni",
        "google/gemini-decision-1",
        "liquid/d1.2",
        "liquid/d1.2-ultra",
        "~liquid/d1-latest",
        "~liquid/d1-ultra-latest",
        "microsoft/microsoft-decision-1.1",
        "nace-ai/drex-max",
        "nace-ai/drex-v2.0",
        "openai/gpt-6-luna-decisions",
        "perplexity/pplx-decider-flash-v1.3:free",
        "perplexity/pplx-decider-v1.3:free",
        "~perplexity/pplx-decider-flash-latest",
        "~perplexity/pplx-decider-latest",
        "respan/span-02",
        "typesafe/jev-1.14",
        "~typesafe/jev-latest",
        "upstage/solar-decide",
        "upstage/solar-decide-flash",
    ],
}


# Backwards-compatible alias for the built-in defaults.
CURATED = DEFAULT_CURATED


def config_path() -> Path:
    env = os.environ.get("SCRAPE_PROVIDERS_CURATED")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return Path(base) / "scrape-providers" / "curated.yaml"


def load_curated() -> dict[str, list[str]]:
    """Return the active curated mapping: the config file if present, else defaults."""
    path = config_path()
    if path.exists():
        data = yaml.safe_load(path.read_text("utf-8")) or {}
        validate_curated(data)
        return data
    return DEFAULT_CURATED


def validate_curated(data: object) -> None:
    """Raise ValueError unless ``data`` is a mapping of provider -> list of str ids."""
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, list) and all(isinstance(i, str) for i in v)
        for k, v in data.items()
    ):
        raise ValueError("curated list must be a mapping of provider name -> list of model ids")


def save_curated(mapping: dict[str, list[str]]) -> Path:
    """Validate and persist ``mapping`` as the curated config; return its path."""
    validate_curated(mapping)
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(mapping, sort_keys=True), "utf-8")
    return path


def curate(provider: Provider) -> Provider:
    """Return a copy of ``provider`` keeping only its curated models.

    Models are ordered to match the curated list. Providers with no curated
    entry are returned with an empty model list.

    A curated id the provider doesn't serve is dropped, but reported on stderr:
    silence here reads exactly like the model being absent from the catalog on
    purpose, when the real cause is usually a typo (`gemini-flash-3.8` for
    `gemini-3.8-flash`) or a vendor renaming an id out from under the list.
    """
    allowed = load_curated().get(provider.name, [])
    by_id = {m.id: m for m in provider.models}
    missing = [i for i in allowed if i not in by_id]
    if missing:
        print(
            f"warning: {provider.name}: {len(missing)} curated model(s) not served: "
            f"{', '.join(missing)}",
            file=sys.stderr,
        )
    models = [by_id[i] for i in allowed if i in by_id]
    return provider.model_copy(update={"models": models})


def auto_curate(
    catalog: dict, *, limit: int = 10, popular: dict[str, list[str]] | None = None
) -> dict[str, list[str]]:
    """Propose a curated mapping from a built catalog, ``limit`` ids per provider.

    ``popular`` maps a provider to its ids ranked by usage (OpenRouter's
    rankings); those come first, in rank order. Every provider is then filled up
    to ``limit`` with its **most recently introduced** models — the merged entry's
    ``introduced``, so a reseller with no dates of its own (Zen) still sorts by
    when the vendor shipped the model. Undated models sort last, then by id, so
    the result is deterministic. A ``:variant`` of an id the provider also serves
    (``gemini-2.5-flash:batch``) is a billing mode of the same model, not a model
    of its own, and is never proposed by recency.

    The result has the same shape as :func:`load_curated`, so it can be saved
    with ``--set-curated`` as-is.
    """
    introduced = {m["name"]: str(m.get("introduced") or "") for m in catalog.get("models", [])}
    out: dict[str, list[str]] = {}
    for provider in catalog.get("providers", []):
        offerings = provider.get("models", [])
        served = {o["provider_model_id"]: o["canonical_id"] for o in offerings}
        chosen = [i for i in (popular or {}).get(provider["name"], []) if i in served][:limit]
        fresh = [
            i for i in served if i not in chosen and not (":" in i and i.split(":")[0] in served)
        ]
        # Stable two-pass sort: by id, then newest first (undated "" sorts last).
        fresh.sort()
        fresh.sort(key=lambda i: introduced.get(served[i], ""), reverse=True)
        out[provider["name"]] = sorted(chosen + fresh[: max(0, limit - len(chosen))])
    return out
