import os

import pytest
import yaml

from scrape_providers import registry
from scrape_providers.cli import main
from scrape_providers.emit import to_markdown, to_yaml
from scrape_providers.models import Endpoint, Model, Pricing, Provider
from scrape_providers.providers.anthropic import _norm, _parse_pricing_table


def test_registry_lists_anthropic():
    assert "anthropic" in registry.available()


def test_emit_is_deterministic_and_prunes_none():
    provider = Provider(
        name="demo",
        endpoints=[Endpoint(protocol="chat_completions", endpoint="/x")],
        models=[Model(id="m1", display_name="M1", pricing=Pricing(input=1.0))],
    )
    out = to_yaml([provider])
    assert to_yaml([provider]) == out  # deterministic
    parsed = yaml.safe_load(out)
    # capabilities live under top-level `models` as a list, name = canonical id
    m1_caps = next(m for m in parsed["models"] if m["name"] == "m1")
    assert m1_caps["display_name"] == "M1"
    # provider entry references the model and carries pricing
    provider = parsed["providers"][0]
    offering = provider["models"][0]
    assert provider["name"] == "demo"
    # protocol/endpoint are hoisted to the provider's endpoints list
    assert provider["endpoints"][0]["protocol"] == "chat_completions"
    assert offering["canonical_id"] == "m1"
    assert offering["provider_model_id"] == "m1"
    assert "protocol" not in offering
    assert "output" not in offering["pricing"]  # None was pruned
    # the merged/intrinsic view is NOT duplicated into the provider offering;
    # only that provider's own reported_* fields ever appear there
    assert "modalities" not in offering
    assert "capabilities" not in offering


def test_canonical_collapse_across_providers():
    from scrape_providers.emit import build_catalog

    # same logical model, different ids per provider
    providers = [
        Provider(name="openai", models=[Model(id="gpt-5.5")]),
        Provider(name="openrouter", models=[Model(id="openai/gpt-5.5")]),
    ]
    catalog = build_catalog(providers)
    # collapsed into a single models entry under the canonical id
    assert [m["name"] for m in catalog["models"]] == ["gpt-5.5"]
    # each provider keeps its own id but references the shared canonical id
    openai_off = catalog["providers"][0]["models"][0]
    openrouter_off = catalog["providers"][1]["models"][0]
    assert openai_off["provider_model_id"] == "gpt-5.5"
    assert openrouter_off["provider_model_id"] == "openai/gpt-5.5"
    assert openai_off["canonical_id"] == openrouter_off["canonical_id"] == "gpt-5.5"


def test_agents_section_and_model_annotation():
    from scrape_providers.emit import build_catalog

    providers = [
        Provider(name="openai", models=[Model(id="gpt-5.5")]),
        Provider(name="anthropic", models=[Model(id="claude-opus-4-8")]),
        Provider(
            name="openrouter",
            models=[Model(id="openai/gpt-5.5"), Model(id="z-ai/glm-5.2")],
        ),
    ]
    catalog = build_catalog(providers)

    # agents section: all known harnesses, fully described
    agents = {a["name"]: a for a in catalog["agents"]}
    assert {"codex", "claude_code", "opencode"} <= set(agents)
    assert agents["codex"]["developer"] == "OpenAI"
    assert agents["codex"]["native_provider"] == "openai"
    assert agents["claude_code"]["native_provider"] == "anthropic"
    # opencode is model-agnostic: no native provider
    assert agents["opencode"]["native_provider"] is None
    # vendored data is folded in (captures are committed)
    assert agents["codex"]["tools"] and agents["codex"]["system_prompt"]

    # models are tagged with the canonical agent that natively drives them
    by_name = {m["name"]: m for m in catalog["models"]}
    assert by_name["gpt-5.5"]["agents"] == ["codex"]  # native + openrouter prefix
    # Anthropic's dashed version is canonicalized to the dotted form
    assert by_name["claude-opus-4.8"]["agents"] == ["claude_code"]
    assert by_name["glm-5.2"]["agents"] == []  # no native agent


def test_no_agents_omits_all_agent_output():
    from scrape_providers.emit import build_catalog

    providers = [Provider(name="openai", models=[Model(id="gpt-5.5")])]
    catalog = build_catalog(providers, include_agents=False)
    assert "agents" not in catalog
    assert catalog["models"][0]["agents"] == []  # pruned away on emit


def test_to_markdown():
    provider = Provider(
        name="demo",
        root_url="https://api.demo",
        endpoints=[Endpoint(protocol="messages", endpoint="/v1/messages")],
        models=[
            Model(
                id="m1",
                display_name="M1",
                context_window=1_000_000,
                max_output_tokens=64000,
                modalities=["text", "image"],
                pricing=Pricing(input=3.0, output=15.0),
            )
        ],
    )
    md = to_markdown([provider])
    assert "## demo" in md
    assert "| M1 |" in md
    assert "messages `/v1/messages`" in md  # endpoints shown in the provider meta line
    assert "1M" in md and "64K" in md
    assert "$3" in md and "$15" in md


def test_endpoint_tools_split_hosted_local():
    from scrape_providers.emit import build_catalog
    from scrape_providers.tools import endpoint_for

    provider = Provider(
        name="openai",
        root_url="https://api.openai.com",
        endpoints=[endpoint_for("openai", "responses", "/v1/responses")],
        models=[Model(id="gpt-5.5")],
    )
    endpoint = build_catalog([provider])["providers"][0]["endpoints"][0]
    assert "local_shell" in endpoint["local_tools"]  # the bash/shell tool, caller-run
    assert "web_search" in endpoint["hosted_tools"]  # runs on the provider
    assert "local_shell" not in endpoint["hosted_tools"]


def test_hosted_tool_types_name_a_nonstandard_declaration():
    from scrape_providers.emit import pruned_catalog
    from scrape_providers.tools import endpoint_for

    provider = Provider(
        name="comparison",
        endpoints=[
            endpoint_for("openrouter", "chat_completions", "/api/v1/chat/completions"),
            endpoint_for("openrouter", "responses", "/api/v1/responses"),
            endpoint_for("openai", "chat_completions", "/v1/chat/completions"),
        ],
        models=[Model(id="gpt-5.5")],
    )
    endpoints = pruned_catalog([provider])["providers"][0]["endpoints"]
    # OpenRouter declares its search as a tool of its own type on both protocols.
    for endpoint in endpoints[:2]:
        assert endpoint["hosted_tool_types"] == {"web_search": "openrouter:web_search"}
    # A standard declaration names no type, and the empty mapping is pruned.
    assert "hosted_tool_types" not in endpoints[2]


def test_endpoint_capabilities_are_provider_protocol_behavior():
    from scrape_providers.emit import build_catalog
    from scrape_providers.tools import endpoint_for

    provider = Provider(
        name="comparison",
        endpoints=[
            endpoint_for("openai", "responses", "/v1/responses"),
            endpoint_for("openrouter", "responses", "/api/v1/responses"),
        ],
        models=[Model(id="gpt-5.5")],
    )
    endpoints = build_catalog([provider])["providers"][0]["endpoints"]
    openai = endpoints[0]["capabilities"]
    openrouter = endpoints[1]["capabilities"]

    # The model can be the same while the provider wire behavior differs.
    assert openai["shell_tool_supported"] is True
    assert openrouter["shell_tool_supported"] is False
    assert openai["server_side_conversation_state_supported"] is True
    assert openrouter["server_side_conversation_state_supported"] is False
    assert openai["previous_response_id_supported"] is True
    assert openrouter["previous_response_id_supported"] is False
    assert openrouter["mcp_supported"] is True


def test_response_compaction_is_openais_alone():
    from scrape_providers.tools import CAPABILITIES

    supported = [
        key for key, caps in CAPABILITIES.items() if caps.get("response_compaction_supported")
    ]
    assert supported == [("openai", "responses")]
    # A gateway speaking the same wire protocol still can't compact for you.
    assert CAPABILITIES[("openrouter", "responses")]["response_compaction_supported"] is False


def test_unknown_endpoint_capabilities_are_pruned():
    provider = Provider(
        name="demo",
        endpoints=[Endpoint(protocol="chat_completions", endpoint="/x")],
        models=[Model(id="m1")],
    )
    parsed = yaml.safe_load(to_yaml([provider]))
    endpoint = parsed["providers"][0]["endpoints"][0]
    assert "capabilities" not in endpoint


def test_registry_lists_all_providers():
    assert set(registry.available()) >= {"anthropic", "deepseek", "google", "openai", "openrouter"}


def test_openrouter_negative_price_sentinel_dropped():
    from scrape_providers.providers import openrouter

    raw = {
        "id": "x/y",
        "pricing": {"prompt": "0.000001", "completion": "-1", "request": "-1"},
    }
    m = openrouter.to_model(raw)
    assert m.pricing.input == 1.0
    assert m.pricing.output is None  # negative sentinel dropped, not -1e6
    assert "per_request" not in m.pricing.extra


def test_openrouter_to_model():
    from scrape_providers.providers import openrouter

    raw = {
        "id": "openai/gpt-5.5",
        "name": "OpenAI: GPT-5.5",
        "context_length": 400000,
        "architecture": {"input_modalities": ["text", "image"]},
        "top_provider": {"max_completion_tokens": 128000},
        "supported_parameters": ["tools", "structured_outputs"],
        "pricing": {"prompt": "0.000005", "completion": "0.00003", "input_cache_read": "0.0000005"},
    }
    m = openrouter.to_model(raw, strip_prefix=True)
    assert m.id == "gpt-5.5"  # prefix stripped
    assert m.context_window == 400000
    assert m.max_output_tokens == 128000
    assert m.modalities == ["text", "image"]
    assert m.capabilities == ["structured_outputs", "tools"]
    # per-token -> per-million
    assert m.pricing.input == 5.0
    assert m.pricing.output == 30.0
    assert m.pricing.extra["cache_read"] == 0.5


def _decision_raw(model_id: str, endpoints: list[str] | None = None) -> dict:
    raw = {
        "id": model_id,
        "name": model_id,
        "context_length": 262144,
        "architecture": {
            "modality": "text+image->decisions",
            "input_modalities": ["text", "image"],
            "output_modalities": ["decisions"],
        },
        "supported_parameters": [],
        "pricing": {"prompt": "0.000000042", "completion": "0"},
    }
    if endpoints is not None:
        raw["endpoints"] = endpoints
    return raw


def test_openrouter_decision_model_to_model():
    from scrape_providers.capabilities import normalize_capabilities
    from scrape_providers.providers import openrouter

    m = openrouter.to_model(_decision_raw("typesafe/jev-1.14"))
    # Output modality `decisions` becomes the capability that marks it.
    assert m.capabilities == ["decisions"]
    assert normalize_capabilities(m.capabilities) == (["decisions"], [])
    assert m.pricing.input == 0.042


def test_openrouter_scrape_adds_decision_models():
    import httpx

    from scrape_providers.emit import pruned_catalog
    from scrape_providers.providers import openrouter
    from scrape_providers.schema import validate_catalog

    chat = {
        "id": "openai/gpt-6-luna",
        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        "supported_parameters": ["tools"],
        "pricing": {"prompt": "0.000001", "completion": "0.000004"},
    }
    decisions = [
        _decision_raw("typesafe/jev-1.14", ["/api/alpha/decisions"]),
        _decision_raw("openai/gpt-6-luna-decisions", ["/api/alpha/decisions"]),
        # Extractions only: not callable as a decision model.
        _decision_raw("cloudflare/clairic", ["/api/alpha/extractions"]),
    ]
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(dict(request.url.params))
        if request.url.params.get("output_modalities") == "decisions":
            return httpx.Response(200, json={"data": decisions})
        return httpx.Response(200, json={"data": [chat]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = openrouter.OpenRouterScraper(client).scrape()
    assert {"output_modalities": "decisions"} in asked
    assert [m.id for m in provider.models] == [
        "openai/gpt-6-luna",
        "typesafe/jev-1.14",
        "openai/gpt-6-luna-decisions",
    ]
    paths = {e.protocol: e.endpoint for e in provider.endpoints}
    assert paths["decisions"] == "/api/alpha/decisions"
    assert paths["systemone"] == "/api/v1/systemone"

    catalog = pruned_catalog([provider], include_agents=False)
    validate_catalog(catalog)
    caps = {m["name"]: m.get("capabilities", []) for m in catalog["models"]}
    assert caps["jev-1.14"] == ["decisions"]
    assert caps["gpt-6-luna-decisions"] == ["decisions"]
    assert "decisions" not in caps["gpt-6-luna"]
    # A decision model cannot chat, so it plays no persona.
    personas = catalog["providers"][0]["personas"]
    assert personas, personas
    for ranked in personas.values():
        assert ranked == ["openai/gpt-6-luna"], personas


def test_parse_openai_pricing_two_tier_and_modality():
    from scrape_providers.providers.openai import parse_openai_pricing

    html = """
    <table>
      <tr><th></th><th>Short context</th><th>Long context</th></tr>
      <tr><td>Model</td><td>Input</td><td>Cached input</td><td>Output</td>
          <td>Input</td><td>Cached input</td><td>Output</td></tr>
      <tr><td>gpt-5.5</td><td>$5.00</td><td>$0.50</td><td>$30.00</td>
          <td>$10.00</td><td>$1.00</td><td>$45.00</td></tr>
    </table>
    <table>
      <tr><th>Model</th><th>Modality</th><th>Input</th><th>Cached input</th><th>Output</th></tr>
      <tr><td>gpt-image-2</td><td>Image</td><td>$8.00</td><td>$2.00</td><td>$30.00</td></tr>
      <tr><td>Text</td><td>$2.50</td><td>$0.625</td><td>-</td><td></td></tr>
    </table>
    <table>
      <tr><th>Model</th><th>Training</th><th>Input</th><th>Cached input</th><th>Output</th></tr>
      <tr><td>o4-mini</td><td>$100 / hour</td><td>$4.00</td><td>$1.00</td><td>$16.00</td></tr>
    </table>
    """
    pricing = parse_openai_pricing(html)
    # two-tier table: takes short-context (standard) input/output + cached
    assert pricing["gpt-5.5"].input == 5.0
    assert pricing["gpt-5.5"].output == 30.0
    assert pricing["gpt-5.5"].extra["cache_read"] == 0.5
    # modality table parsed; the "Text" sub-row is not treated as a model
    assert pricing["gpt-image-2"].input == 8.0
    assert "Text" not in pricing
    # fine-tuning ("Training") table is skipped entirely
    assert "o4-mini" not in pricing


def test_parse_gemini_pricing_headline_tier_and_slugify():
    from scrape_providers.providers.google import parse_gemini_pricing

    html = """
    <h2>Gemini 3.1 Flash Image (Nano Banana 2) \U0001f34c</h2>
    <h3>Standard</h3>
    <table>
      <tr><th></th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
      <tr><td>Input price</td><td>Not available</td><td>$0.50</td></tr>
      <tr><td>Output price (including thinking tokens)</td><td>Not available</td><td>$3.00</td></tr>
      <tr><td>Context caching price</td><td>Not available</td><td>$0.05</td></tr>
    </table>
    <h3>Batch</h3>
    <table>
      <tr><th></th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
      <tr><td>Input price</td><td>Not available</td><td>$0.25</td></tr>
      <tr><td>Output price (including thinking tokens)</td><td>Not available</td><td>$1.50</td></tr>
    </table>
    <h2>Gemma 4</h2>
    <table>
      <tr><th></th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
      <tr><td>Input price</td><td>Free of charge</td><td>Not available</td></tr>
      <tr><td>Output price</td><td>Free of charge</td><td>Not available</td></tr>
    </table>
    """
    pricing = parse_gemini_pricing(html)
    # heading's parenthetical nickname + emoji dropped; slug matches the OpenRouter id
    assert "gemini-3.1-flash-image" in pricing
    opus = pricing["gemini-3.1-flash-image"]
    # the Standard tier is the headline; Batch's discounted rate is ignored
    assert opus.input == 0.50
    assert opus.output == 3.00
    assert opus.extra["cache_read"] == 0.05
    # a model with no priced tier ("Not available" everywhere) emits nothing
    assert "gemma-4" not in pricing


def test_parse_gemini_pricing_skips_per_image_models():
    from scrape_providers.providers.google import parse_gemini_pricing

    html = """
    <h2>Gemini 2.5 Flash Image (Nano Banana) \U0001f34c</h2>
    <h3>Standard</h3>
    <table>
      <tr><th></th><th>Free Tier</th><th>Paid Tier, per 1M tokens in USD</th></tr>
      <tr><td>Input price</td><td>Not available</td><td>$0.30 (text / image)</td></tr>
      <tr><td>Output price</td><td>Not available</td><td>$0.039 per image*</td></tr>
    </table>
    """
    # the output is priced per image, not per token: the whole model is skipped
    # so the scraper falls back to OpenRouter's per-token rate (a partial
    # override would clobber the fallback's output figure)
    assert parse_gemini_pricing(html) == {}


def test_google_filters_openrouter_prefix_and_overrides_pricing(monkeypatch):
    from scrape_providers.providers import google

    raw_models = [
        {
            "id": "google/gemini-3.5-flash",
            "name": "Google: Gemini 3.5 Flash",
            "context_length": 1048576,
            "architecture": {"input_modalities": ["text", "image"]},
            "top_provider": {"max_completion_tokens": 65536},
            "supported_parameters": ["tools"],
            "pricing": {"prompt": "0.0000015", "completion": "0.000009"},
        },
        {"id": "openai/gpt-5.5", "pricing": {}},  # non-google: must be filtered out
    ]
    monkeypatch.setattr(google.openrouter, "fetch_models", lambda client: raw_models)
    scraper = google.GoogleScraper(client=object())
    scraper._fetch_native_pricing = lambda: {"gemini-3.5-flash": Pricing(input=1.0, output=5.0)}
    provider = scraper.scrape()
    assert [m.id for m in provider.models] == ["gemini-3.5-flash"]
    # native pricing override wins over OpenRouter's routed rate
    assert provider.models[0].pricing.input == 1.0
    assert provider.models[0].pricing.output == 5.0
    assert [e.protocol for e in provider.endpoints] == ["generate_content", "chat_completions"]


def test_curate_filters_and_orders():
    from scrape_providers.curation import CURATED, curate

    provider = Provider(
        name="anthropic",
        models=[
            Model(id="claude-sonnet-4-6"),
            Model(id="old-noise-model"),
            Model(id="claude-opus-4-8"),
        ],
    )
    curated = curate(provider)
    ids = [m.id for m in curated.models]
    # noise dropped; kept models follow the curated order, not scrape order
    assert "old-noise-model" not in ids
    assert ids == [i for i in CURATED["anthropic"] if i in {"claude-opus-4-8", "claude-sonnet-4-6"}]


def test_is_open_source():
    from scrape_providers.oss import is_open_source

    assert is_open_source("z-ai/glm-5.2")
    assert is_open_source("deepseek/deepseek-v4-pro")
    assert is_open_source("openai/gpt-oss-120b")  # name marker on a closed vendor
    assert is_open_source("google/gemma-3-27b")
    assert not is_open_source("openai/gpt-5.5")
    assert not is_open_source("anthropic/claude-opus-4-8")
    assert not is_open_source("claude-opus-4-8")  # no prefix, proprietary name


def test_tokens_formatting():
    from scrape_providers.emit import _tokens

    assert _tokens(1_000_000) == "1M"
    assert _tokens(1_050_000) == "1.05M"
    assert _tokens(1_048_576) == "1.05M"
    assert _tokens(65536) == "65.54K"
    assert _tokens(64000) == "64K"
    assert _tokens(None) == "—"


def test_anthropic_pricing_retries_until_plausible(monkeypatch):
    from scrape_providers.providers import anthropic

    short = (
        "<table><tr><th>Model</th><th>Base Input Tokens</th><th>Output Tokens</th></tr>"
        "<tr><td>Claude Opus 4.8</td><td>$5 / MTok</td><td>$25 / MTok</td></tr></table>"
    )
    rows = "".join(
        f"<tr><td>Model {i}</td><td>${i} / MTok</td><td>${i} / MTok</td></tr>" for i in range(8)
    )
    full = f"<table><tr><th>Model</th><th>Base Input Tokens</th><th>Output Tokens</th></tr>{rows}</table>"

    class FakeResp:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

    pages = iter([short, full])

    class FakeClient:
        def get(self, *a, **k):
            return FakeResp(next(pages))

    monkeypatch.setattr(anthropic.time, "sleep", lambda *_: None)
    scraper = anthropic.AnthropicScraper(client=FakeClient())
    pricing = scraper._fetch_pricing()
    # first (short) page had 1 model < MIN; retried and kept the fuller parse
    assert len(pricing) >= anthropic.MIN_PRICED_MODELS


def test_anthropic_pricing_normalizes_sonnet_intro_row():
    html = """
    <table>
      <tr>
        <th>Model</th><th>Base Input Tokens</th><th>5m Cache Writes</th>
        <th>1h Cache Writes</th><th>Cache Hits & Refreshes</th><th>Output Tokens</th>
      </tr>
      <tr>
        <td>Claude Sonnet 5 through August 31, 2026</td><td>$2 / MTok</td>
        <td>$2.50 / MTok</td><td>$4 / MTok</td><td>$0.20 / MTok</td>
        <td>$10 / MTok</td>
      </tr>
      <tr>
        <td>Claude Sonnet 5 starting September 1, 2026</td><td>$3 / MTok</td>
        <td>$3.75 / MTok</td><td>$6 / MTok</td><td>$0.30 / MTok</td>
        <td>$15 / MTok</td>
      </tr>
    </table>
    """
    pricing = _parse_pricing_table(html)
    sonnet = pricing[_norm("Claude Sonnet 5")]
    assert sonnet.input == 2.0
    assert sonnet.output == 10.0
    assert sonnet.extra["cache_read"] == 0.2


def test_arena_parse_overall_block_and_join():
    from scrape_providers import arena
    from scrape_providers.models import Model, Provider

    def row(rank, name, rating, votes):
        return (
            f'"rank":{rank},"rankUpper":{rank},"rankLower":{rank},'
            f'"modelKey":"{name}-text","modelDisplayName":"{name}",'
            f'"rating":{rating},"ratingUpper":{rating},"ratingLower":{rating},"votes":{votes}'
        )

    # overall block (ranks 1-3) then a second category restarting at rank 1
    html = (
        row(1, "claude-fable-5", 1507.59, 4297)
        + row(2, "gpt-5.5", 1474.85, 9000)
        + row(3, "claude-opus-4-8", 1477.85, 8000)
        + row(1, "gpt-5.5", 1490.0, 100)  # coding category: must be ignored
    ).replace('"', '\\"')

    scores = arena._parse(html)
    assert len(scores) == 3  # only the overall block
    assert scores["gpt-5.5"].elo == 1474.85  # not the coding-category 1490

    providers = [Provider(name="openai", models=[Model(id="gpt-5.5"), Model(id="gpt-5.5-pro")])]
    arena.annotate(providers, scores)
    models = {m.id: m for m in providers[0].models}
    assert models["gpt-5.5"].arena.rank == 2
    # exact-match only: gpt-5.5-pro must NOT inherit gpt-5.5's score
    assert models["gpt-5.5-pro"].arena is None


def test_arena_effort_variants_fall_back_to_base_model():
    from scrape_providers import arena
    from scrape_providers.models import ArenaScore, Model, Provider

    scores = {
        "gpt-5.5": ArenaScore(rank=9, elo=1477.0, votes=100),
        "gpt-5.5-high": ArenaScore(rank=4, elo=1482.0, votes=100),
        "claude-opus-5-high": ArenaScore(rank=1, elo=1493.0, votes=100),
        "claude-opus-5-max": ArenaScore(rank=2, elo=1488.0, votes=100),
        "muse-spark-1.2 (xhigh)": ArenaScore(rank=3, elo=1499.0, votes=100),
        "gemini-3-flash (thinking-minimal)": ArenaScore(rank=8, elo=1458.0, votes=100),
        "claude-sonnet-4-5-20250929-high-32k": ArenaScore(rank=7, elo=1460.0, votes=100),
        "gpt-5.5-pro-high": ArenaScore(rank=5, elo=1470.0, votes=100),
    }
    providers = [
        Provider(
            name="test",
            models=[
                Model(id="gpt-5.5"),
                Model(id="claude-opus-5"),
                Model(id="muse-spark-1.2"),
                Model(id="gemini-3-flash"),
                Model(id="claude-sonnet-4-5"),
                Model(id="gpt-5.5-pro"),
                Model(id="gpt-6"),
            ],
        )
    ]
    arena.annotate(providers, scores)
    models = {m.id: m for m in providers[0].models}

    # An exact row always wins over an effort variant of the same model.
    assert models["gpt-5.5"].arena.elo == 1477.0
    assert models["gemini-3-flash"].arena is None or models["gemini-3-flash"].arena.elo == 1458.0

    # A model the board scores only as effort variants picks up the strongest.
    assert models["claude-opus-5"].arena.elo == 1493.0
    # Parenthesized and context-qualified forms strip too.
    assert models["muse-spark-1.2"].arena.elo == 1499.0
    assert models["claude-sonnet-4-5"].arena.elo == 1460.0

    # `-pro` is a different model, not an effort knob: it takes its own variant
    # row and never gpt-5.5's.
    assert models["gpt-5.5-pro"].arena.elo == 1470.0
    # Nothing invented for a model the board doesn't list at all.
    assert models["gpt-6"].arena is None


def test_model_dates_prefer_the_vendor_over_resellers():
    from datetime import date

    from scrape_providers.emit import build_catalog
    from scrape_providers.models import Model, Provider

    providers = [
        # A reseller listed it later than the vendor released it.
        Provider(
            name="openrouter",
            models=[
                Model(id="anthropic/claude-opus-4.8", introduced=date(2026, 5, 30)),
                Model(id="moonshotai/kimi-k3", introduced=date(2026, 3, 9)),
            ],
        ),
        Provider(
            name="anthropic",
            models=[Model(id="claude-opus-4-8", introduced=date(2026, 5, 28))],
        ),
        # Open-weight model no first-party provider in the catalog serves: the
        # earliest reseller date is the best bound available.
        Provider(name="fireworks", models=[Model(id="kimi-k3", introduced=date(2026, 3, 4))]),
    ]
    models = {m["name"]: m for m in build_catalog(providers, include_agents=False)["models"]}

    # Vendor wins outright — not the earliest of the two, the vendor's.
    assert models["claude-opus-4.8"]["introduced"] == "2026-05-28"
    # No vendor present: earliest reseller.
    assert models["kimi-k3"]["introduced"] == "2026-03-04"
    # Dates are a base-model fact, so they never appear on an offering.
    catalog = build_catalog(providers, include_agents=False)
    for provider in catalog["providers"]:
        for offering in provider["models"]:
            assert "introduced" not in offering and "updated" not in offering


def test_deepseek_version_row_gives_in_place_revision_date():
    from datetime import date

    from scrape_providers.providers.deepseek import parse_versions

    html = """
    <table>
      <tr><th>模型</th><th>deepseek-v4-flash</th><th>deepseek-v4-pro</th>
          <th>deepseek-v4-flash-vision-exp</th></tr>
      <tr><td>模型版本</td><td>DeepSeek-V4-Flash-0731</td><td>DeepSeek-V4-Pro-0813</td>
          <td>DeepSeek-V4-Flash-Vision-Exp</td></tr>
    </table>
    """
    got = parse_versions(html, today=date(2026, 9, 7))
    assert got == {
        "deepseek-v4-flash": date(2026, 7, 31),
        "deepseek-v4-pro": date(2026, 8, 13),
    }
    # A build dated after today belongs to last year, not the future.
    assert parse_versions(html, today=date(2026, 8, 1))["deepseek-v4-pro"] == date(2025, 8, 13)
    # No dated suffix -> no claim.
    assert "deepseek-v4-flash-vision-exp" not in got


@pytest.mark.parametrize(
    ("provider", "models", "orchestrate"),
    [
        (
            "openai",
            [
                "gpt-6-luna",
                "gpt-6.1-terra",
                "gpt-6.1-sol",
                "gpt-6.2-sol",
                "gpt-6-astra",
                "gpt-6.2-astra",
                "gpt-6.2-astra-pro",
                "gpt-oss-120b",
            ],
            ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra"],
        ),
        (
            "anthropic",
            [
                "claude-haiku-5-5",
                "claude-sonnet-5-5",
                "claude-opus-5-5",
                "claude-fable-5-1",
                "claude-fable-5-2-20261109",
                "claude-fable-5-2",
            ],
            ["claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5"],
        ),
    ],
)
def test_first_party_personas_use_latest_capability_tiers(provider, models, orchestrate):
    from scrape_providers.emit import pruned_catalog

    catalog = pruned_catalog([Provider(name=provider, models=[Model(id=id) for id in models])])
    entry = catalog["providers"][0]
    assert entry["personas"]["orchestrate"] == orchestrate
    assert all(len(choices) <= 3 for choices in entry["personas"].values())
    assert set(models) == {model["provider_model_id"] for model in entry["models"]}
    assert entry["personas"]["summarize"][0] in {"gpt-6-luna", "claude-haiku-5-5"}


def test_personas_rank_by_strength_then_cost():
    from scrape_providers.personas import PERSONAS, build_personas

    offerings = [
        {"canonical_id": "top", "provider_model_id": "top", "pricing": {"input": 10, "output": 50}},
        {"canonical_id": "mid", "provider_model_id": "mid", "pricing": {"input": 3, "output": 15}},
        {
            "canonical_id": "cheap",
            "provider_model_id": "cheap",
            "pricing": {"input": 1, "output": 5},
        },
        # Weaker than `mid` and dearer: ranked below it, but still nameable.
        {"canonical_id": "dud", "provider_model_id": "dud", "pricing": {"input": 8, "output": 40}},
        # Nothing in its family is scored: ranks in the price-only tail.
        {
            "canonical_id": "unrated",
            "provider_model_id": "unrated",
            "pricing": {"input": 1, "output": 2},
        },
        # No price at all: can't be placed on either axis.
        {"canonical_id": "top", "provider_model_id": "unpriced", "pricing": None},
    ]
    strength = {"top": 1500.0, "mid": 1450.0, "cheap": 1400.0, "dud": 1420.0}
    got = build_personas(offerings, strength)

    assert list(got) == list(PERSONAS)
    # Strength-led personas take the strongest first, cost-led ones the cheapest.
    assert got["orchestrate"][0] == "top"
    assert got["plan"][0] == "top"
    assert got["summarize"][0] == "cheap"
    assert got["explore"][0] == "cheap"

    for ranked in got.values():
        # Everything priced is ranked, dominated or not — nothing is discarded.
        assert set(ranked) == {"top", "mid", "cheap", "dud", "unrated"}
        # A model whose strength is only implied ranks below every measured one.
        assert ranked.index("unrated") == len(ranked) - 1
        # Only the unpriceable offering is left out.
        assert "unpriced" not in ranked

    # `dud` is dominated by `mid` (weaker and dearer), so it never outranks it.
    assert got["orchestrate"].index("dud") > got["orchestrate"].index("mid")


def test_personas_inherit_strength_from_the_model_a_variant_is_of():
    from scrape_providers.personas import build_personas, resolve_strength

    strength = {"muse-spark-1.2": 1499.0, "gpt-5.6-sol": 1483.0, "gpt-oss-120b": 1352.0}

    # A packaging variant is the same weights at a different price, and a newer
    # version of a scored line is at least as strong as the version it replaces.
    assert resolve_strength("muse-spark-1.2-contributor", strength) == 1499.0
    assert resolve_strength("muse-spark-1.3", strength) == 1499.0
    assert resolve_strength("muse-spark-1.3-contributor", strength) == 1499.0
    assert resolve_strength("gpt-5.6-sol-pro", strength) == 1483.0

    # But a different tier of the same brand, or a different parameter count,
    # is a different model and inherits nothing.
    assert resolve_strength("claude-haiku-4.5", {"claude-opus-5": 1493.0}) is None
    assert resolve_strength("gpt-oss-20b", strength) is None

    # The discounted variant is the same strength and cheaper, so a cost-led
    # persona must prefer it over the model it is a variant of.
    offerings = [
        {
            "canonical_id": "muse-spark-1.2",
            "provider_model_id": "muse-spark-1.2",
            "pricing": {"input": 1.25, "output": 4.25},
        },
        {
            "canonical_id": "muse-spark-1.2-contributor",
            "provider_model_id": "muse-spark-1.2-contributor",
            "pricing": {"input": 0.1, "output": 0.2},
        },
    ]
    got = build_personas(offerings, strength)
    assert got["summarize"][0] == "muse-spark-1.2-contributor"
    assert set(got["orchestrate"]) == {"muse-spark-1.2", "muse-spark-1.2-contributor"}


def test_personas_break_ties_on_recency():
    from scrape_providers.personas import build_personas

    # Same family, so 1.3 inherits 1.2's Elo as a floor, and both cost the same:
    # equal on strength and on price, which is exactly when recency should decide.
    offerings = [
        {
            "canonical_id": "muse-spark-1.2",
            "provider_model_id": "muse-spark-1.2",
            "pricing": {"input": 1.25, "output": 4.25},
        },
        {
            "canonical_id": "muse-spark-1.3",
            "provider_model_id": "muse-spark-1.3",
            "pricing": {"input": 1.25, "output": 4.25},
        },
    ]
    strength = {"muse-spark-1.2": 1499.0}
    released = {"muse-spark-1.2": "2026-05-14", "muse-spark-1.3": "2026-09-02"}

    # Without dates the tie falls to the id, which puts the older version first.
    assert build_personas(offerings, strength)["orchestrate"][0] == "muse-spark-1.2"
    # With them, the newer model wins every persona.
    got = build_personas(offerings, strength, released)
    for ranked in got.values():
        assert ranked[0] == "muse-spark-1.3"

    # Recency never outranks a real difference on either axis: make 1.2 cheaper
    # and a cost-led persona must take it despite being older.
    offerings[0]["pricing"] = {"input": 0.1, "output": 0.2}
    cheaper = build_personas(offerings, strength, released)
    assert cheaper["summarize"][0] == "muse-spark-1.2"

    # An undated model sorts after a dated one it otherwise ties with. (Rebuild
    # the equal-price pair: the block above deliberately made 1.2 cheaper.)
    tied = [{**offerings[0], "pricing": {"input": 1.25, "output": 4.25}}, offerings[1]]
    partial = build_personas(tied, strength, {"muse-spark-1.3": "2026-09-02"})
    assert partial["orchestrate"][0] == "muse-spark-1.3"

    # A packaging variant rarely has a dated entry of its own, so it inherits the
    # date of the model it is a variant of, the way it inherits that model's Elo.
    variants = [
        {
            "canonical_id": "muse-spark-1.2-contributor",
            "provider_model_id": "muse-spark-1.2-contributor",
            "pricing": {"input": 0.1, "output": 0.2},
        },
        {
            "canonical_id": "muse-spark-1.3-contributor",
            "provider_model_id": "muse-spark-1.3-contributor",
            "pricing": {"input": 0.1, "output": 0.2},
        },
    ]
    ranked = build_personas(variants, strength, released)["orchestrate"]
    assert ranked == ["muse-spark-1.3-contributor", "muse-spark-1.2-contributor"]


def test_personas_use_merged_elo_and_provider_prices():
    from scrape_providers.emit import build_catalog
    from scrape_providers.models import ArenaScore, Model, Provider

    # Only the reseller's id matches the arena board; the other provider serves
    # the same canonical model under a mangled id and must still inherit it.
    providers = [
        Provider(
            name="openrouter",
            models=[
                Model(id="z-ai/glm-5.3", arena=ArenaScore(rank=20, elo=1482.0), pricing=None),
            ],
        ),
        Provider(
            name="fireworks",
            models=[
                Model(id="accounts/fireworks/models/glm-5p3", pricing=None),
            ],
        ),
    ]
    for p in providers:
        for m in p.models:
            m.pricing = __import__("scrape_providers.models", fromlist=["Pricing"]).Pricing(
                input=1.4, output=4.4
            )
    catalog = build_catalog(providers, include_agents=False)
    fireworks = next(p for p in catalog["providers"] if p["name"] == "fireworks")
    assert fireworks["personas"]["code"] == ["accounts/fireworks/models/glm-5p3"]


def test_deepseek_native_pricing_parse():
    from scrape_providers.providers.deepseek import _parse_pricing

    # transposed table: models as columns, with rowspan (PRICING) and colspan rows
    html = """
    <table>
      <tr><th>MODEL</th><td>deepseek-v4-flash(1)</td><td>deepseek-v4-pro</td></tr>
      <tr><td>CONTEXT LENGTH</td><td>1M</td></tr>
      <tr><td>MAX OUTPUT</td><td>MAXIMUM: 384K</td></tr>
      <tr><td>FEATURES</td><td>Json Output</td><td>✓</td><td>✓</td></tr>
      <tr><td>PRICING</td><td>1M INPUT TOKENS (CACHE HIT)</td><td>$0.0028</td><td>$0.003625</td></tr>
      <tr><td>1M INPUT TOKENS (CACHE MISS)</td><td>$0.14</td><td>$0.435</td></tr>
      <tr><td>1M OUTPUT TOKENS</td><td>$0.28</td><td>$0.87</td></tr>
    </table>
    """
    details = _parse_pricing(html)
    flash = details["deepseek-v4-flash"]  # footnote stripped
    assert flash["context_window"] == 1_000_000  # colspan broadcast
    assert flash["max_output_tokens"] == 384_000
    assert flash["pricing"].input == 0.14  # cache-miss is the headline input
    assert flash["pricing"].extra["cache_read"] == 0.0028  # cache-hit
    assert details["deepseek-v4-pro"]["pricing"].output == 0.87
    assert "json_output" in flash["capabilities"]


def test_deepseek_pricing_takes_the_peak_tier():
    from scrape_providers.providers.deepseek import _parse_pricing

    # The page splits every price over OFF-PEAK / PEAK sub-rows beneath the row
    # that names it, off-peak being half the peak rate. Only the standard (peak)
    # rate belongs in the catalog: off-peak is a discount for scheduling around
    # the peak window.
    html = """
    <table>
      <tr><th>MODEL</th><td>deepseek-flash</td><td>deepseek-v4-pro</td></tr>
      <tr><td>PRICING(2)</td><td>1M INPUT TOKENS(CACHE HIT)</td><td>OFF-PEAK</td>
          <td>$0.003</td><td>$0.022</td></tr>
      <tr><td>PEAK</td><td>$0.006</td><td>$0.044</td></tr>
      <tr><td>1M INPUT TOKENS(CACHE MISS)</td><td>OFF-PEAK</td>
          <td>$0.15</td><td>$0.66</td></tr>
      <tr><td>PEAK</td><td>$0.3</td><td>$1.32</td></tr>
      <tr><td>1M OUTPUT TOKENS</td><td>OFF-PEAK</td><td>$0.6</td><td>$1.98</td></tr>
      <tr><td>PEAK</td><td>$1.2</td><td>$3.96</td></tr>
    </table>
    """
    details = _parse_pricing(html)
    flash = details["deepseek-flash"]["pricing"]
    assert flash.input == 0.3  # cache-miss, peak
    assert flash.output == 1.2
    assert flash.extra["cache_read"] == 0.006  # cache-hit, peak
    assert details["deepseek-v4-pro"]["pricing"].input == 1.32
    assert details["deepseek-v4-pro"]["pricing"].output == 3.96


def test_deepseek_web_search_is_a_capability_of_v4_pro_only():
    from scrape_providers.providers.deepseek import _build_models

    # The Responses API runs `web_search` server-side, but ignores it for
    # deepseek-flash; the standalone Search API is not a model capability at all
    # (it lives on the endpoints — see the surfaces test below).
    models = {m.id: m for m in _build_models(["deepseek-flash", "deepseek-v4-pro"], {}, {})}
    assert "web_search" in models["deepseek-v4-pro"].capabilities
    assert "web_search" not in models["deepseek-flash"].capabilities


def test_deepseek_web_search_and_web_fetch_are_distinct_surfaces():
    from scrape_providers.tools import endpoint_for

    # Model surfaces: the Responses built-in tool (v4-pro only) and Anthropic's
    # server-side tool on the messages surface. Chat Completions has neither.
    assert endpoint_for("deepseek", "responses", "/responses").hosted_tools == ["web_search"]
    assert endpoint_for("deepseek", "messages", "/x").hosted_tools == ["web_search"]
    assert endpoint_for("deepseek", "chat_completions", "/chat/completions").hosted_tools == []
    # The standalone Search & Fetch APIs take no model in the request and are
    # billed per call, so they are endpoints of their own.
    search = endpoint_for("deepseek", "search", "/v1/tools/search")
    fetch = endpoint_for("deepseek", "fetch", "/v1/tools/fetch")
    assert search.hosted_tools == ["web_search"]
    assert fetch.hosted_tools == ["web_fetch"]
    assert not search.local_tools and not fetch.local_tools


def test_deepseek_tool_api_endpoints_are_schema_valid():
    from scrape_providers.emit import pruned_catalog
    from scrape_providers.models import Model, Provider
    from scrape_providers.schema import validate_catalog
    from scrape_providers.tools import endpoint_for

    # `search` and `fetch` are protocols of their own; the schema's enum has to
    # admit them or every catalog carrying a DeepSeek endpoint fails to validate.
    provider = Provider(
        name="deepseek",
        root_url="https://api.deepseek.com",
        endpoints=[
            endpoint_for("deepseek", "search", "/v1/tools/search"),
            endpoint_for("deepseek", "fetch", "/v1/tools/fetch"),
        ],
        models=[Model(id="deepseek-v4-pro", pricing=Pricing(input=1.32, output=3.96))],
    )
    validate_catalog(pruned_catalog([provider], include_agents=False))


def test_catalog_validates_against_schema():
    import jsonschema
    from datetime import date

    from scrape_providers.emit import pruned_catalog
    from scrape_providers.models import ArenaScore, Model, Pricing, Provider
    from scrape_providers.schema import validate_catalog
    from scrape_providers.tools import endpoint_for

    providers = [
        Provider(
            name="anthropic",
            root_url="https://api.anthropic.com",
            endpoints=[endpoint_for("anthropic", "messages", "/v1/messages")],
            models=[
                Model(
                    id="claude-opus-4-8",
                    display_name="Claude Opus 4.8",
                    context_window=1_000_000,
                    max_output_tokens=128000,
                    modalities=["text", "image"],
                    open_source=False,
                    introduced=date(2026, 5, 28),
                    updated=date(2026, 8, 13),
                    pricing=Pricing(input=5.0, output=25.0, extra={"cache_read": 0.5}),
                    arena=ArenaScore(rank=12, elo=1477.85, votes=13316),
                )
            ],
        )
    ]
    catalog = pruned_catalog(providers)
    validate_catalog(catalog)  # valid (incl. the agents section): should not raise
    assert catalog["agents"]  # agents section is emitted and schema-valid
    assert catalog["providers"][0]["endpoints"][0]["capabilities"]["shell_tool_supported"]
    # Dates reach the catalog as ISO strings (`format: date`), on the merged
    # model entry only, and personas rank the provider's own lineup.
    assert catalog["models"][0]["introduced"] == "2026-05-28"
    assert catalog["models"][0]["updated"] == "2026-08-13"
    assert catalog["providers"][0]["personas"]["plan"] == ["claude-opus-4-8"]

    # a malformed date must fail validation
    bad_date = pruned_catalog(providers)
    bad_date["models"][0]["introduced"] = "28/05/2026"
    with pytest.raises(jsonschema.ValidationError):
        validate_catalog(bad_date)

    # personas are a closed vocabulary (additionalProperties: false)
    bad_persona = pruned_catalog(providers)
    bad_persona["providers"][0]["personas"]["vibe"] = ["claude-opus-4-8"]
    with pytest.raises(jsonschema.ValidationError):
        validate_catalog(bad_persona)

    # an unknown protocol must fail validation
    bad = pruned_catalog(providers)
    bad["providers"][0]["endpoints"][0]["protocol"] = "grpc"
    with pytest.raises(jsonschema.ValidationError):
        validate_catalog(bad)

    # behavioral capability names are a strict, queryable vocabulary
    bad_capability = pruned_catalog(providers)
    bad_capability["providers"][0]["endpoints"][0]["capabilities"]["telepathy"] = True
    with pytest.raises(jsonschema.ValidationError):
        validate_catalog(bad_capability)

    # a stray key in an agent entry must fail (additionalProperties: false)
    bad_agent = pruned_catalog(providers)
    bad_agent["agents"][0]["bogus"] = 1
    with pytest.raises(jsonschema.ValidationError):
        validate_catalog(bad_agent)


def test_cli_validate_file(tmp_path, capsys):
    from scrape_providers.emit import to_yaml
    from scrape_providers.models import Endpoint, Model, Pricing, Provider

    provider = Provider(
        name="anthropic",
        root_url="https://api.anthropic.com",
        endpoints=[Endpoint(protocol="messages", endpoint="/v1/messages")],
        models=[
            Model(
                id="claude-opus-4-8",
                pricing=Pricing(input=5.0, output=25.0),
            )
        ],
    )
    good = tmp_path / "catalog.yaml"
    good.write_text(to_yaml([provider]))
    assert main(["--validate-file", str(good)]) == 0
    assert "valid" in capsys.readouterr().out

    # tamper: unknown protocol
    bad = tmp_path / "bad.yaml"
    bad.write_text(to_yaml([provider]).replace("protocol: messages", "protocol: telepathy"))
    assert main(["--validate-file", str(bad)]) == 1
    err = capsys.readouterr().err
    assert "protocol" in err

    # non-existent file is reported, not crashed
    assert main(["--validate-file", str(tmp_path / "nope.yaml")]) == 1


def test_provider_names_have_no_slash():
    # --show splits PROVIDER/MODEL on the first '/', which requires this invariant
    assert all("/" not in name for name in registry.available())


def test_cli_show_argument_parsing(capsys):
    # missing slash -> usage error
    assert main(["--show", "deepseek-v4-pro"]) == 1
    assert "PROVIDER/MODEL" in capsys.readouterr().err
    # unknown provider
    assert main(["--show", "nope/x"]) == 1
    assert "unknown provider" in capsys.readouterr().err


def test_index_tools_normalizes_shapes():
    from scrape_providers.agent_profiles import index_tools

    # Anthropic-style raw tools array
    anthropic = [{"name": "Bash", "input_schema": {"type": "object", "properties": {}}}]
    assert index_tools(anthropic)["Bash"]["type"] == "object"

    # OpenAI responses-style, wrapped in {"tools": [...]}
    openai = {"tools": [{"name": "shell", "parameters": {"type": "object"}}]}
    assert "shell" in index_tools(openai)

    # OpenAI function-wrapped
    fn = [{"type": "function", "function": {"name": "apply_patch", "parameters": {"x": 1}}}]
    assert index_tools(fn)["apply_patch"] == {"x": 1}

    # already indexed
    assert index_tools({"read": {"type": "object"}})["read"]["type"] == "object"

    # typed built-in tools (no name) are kept, keyed by `type`
    builtins = [
        {"type": "web_search", "external_web_access": False},
        {"type": "function", "name": "exec_command", "parameters": {"type": "object"}},
    ]
    idx = index_tools(builtins)
    assert idx["web_search"]["external_web_access"] is False
    assert "exec_command" in idx


def test_cli_agent_tool_schema_no_capture(capsys, monkeypatch):
    from scrape_providers import agent_profiles

    # no vendored capture -> helpful error, exit 1 (not a crash)
    monkeypatch.setattr(agent_profiles, "load_schemas", lambda agent: {})
    assert main(["--agent-tool-schema", "codex"]) == 1
    assert "no vendored schemas" in capsys.readouterr().err
    # unknown agent -> error
    assert main(["--agent-tool-schema", "nope/Bash"]) == 1
    assert "unknown agent" in capsys.readouterr().err


def test_cli_agent_tool_schema_reads_capture(capsys):
    # the committed codex capture is read back, including built-in tools
    assert main(["--agent-tool-schema", "codex/web_search"]) == 0
    assert "web_search" in capsys.readouterr().out


def test_tool_names_prefers_capture(monkeypatch):
    from scrape_providers import agent_profiles

    # capture present -> names derived from it (sorted)
    monkeypatch.setattr(
        agent_profiles, "load_schemas", lambda a: {"exec_command": {}, "web_search": {}}
    )
    assert agent_profiles.tool_names("codex") == ["exec_command", "web_search"]
    assert agent_profiles.has_capture("codex")

    # no capture -> curated fallback
    monkeypatch.setattr(agent_profiles, "load_schemas", lambda a: {})
    assert agent_profiles.tool_names("codex") == agent_profiles.AGENT_PROFILES["codex"]["tools"]
    assert not agent_profiles.has_capture("codex")


def test_tool_descriptions_from_capture():
    from scrape_providers import agent_profiles

    descs = agent_profiles.tool_descriptions("codex")
    assert "apply_patch" in descs and descs["apply_patch"]  # has text
    assert descs.get("web_search", "") == ""  # built-in: no description


def test_extract_system_prompt_shapes():
    from scripts.capture.capture_tools import extract_system_prompt

    # Anthropic: system as text blocks
    assert (
        extract_system_prompt(
            {"system": [{"type": "text", "text": "You are Claude."}], "messages": []}
        )
        == "You are Claude."
    )
    # OpenAI Responses: instructions string
    assert extract_system_prompt({"instructions": "Be helpful.", "input": []}) == "Be helpful."
    # Chat completions: leading system turn, stops at first user turn
    assert (
        extract_system_prompt(
            {
                "messages": [
                    {"role": "system", "content": "Rules."},
                    {"role": "user", "content": "ignore me"},
                ]
            }
        )
        == "Rules."
    )


def test_cli_agent_system_prompt(capsys, monkeypatch, tmp_path):
    from scrape_providers import agent_profiles

    # no vendored prompt -> helpful error, exit 1
    monkeypatch.setattr(agent_profiles, "system_prompt", lambda agent: None)
    assert main(["--agent-system-prompt", "codex"]) == 1
    assert "no vendored system prompt" in capsys.readouterr().err
    # unknown agent -> error
    assert main(["--agent-system-prompt", "nope"]) == 1
    assert "unknown agent" in capsys.readouterr().err
    # present -> printed
    monkeypatch.setattr(agent_profiles, "system_prompt", lambda agent: "You are Codex.")
    assert main(["--agent-system-prompt", "codex"]) == 0
    assert "You are Codex." in capsys.readouterr().out


def test_cli_list_agents(capsys):
    assert main(["--list-agents"]) == 0
    out = capsys.readouterr().out
    assert "codex" in out and "claude_code" in out


def test_cli_list_agent_tools(capsys):
    # specific harness -> bare tool names, one per line (from the capture)
    assert main(["--list-agent-tools", "codex"]) == 0
    out = capsys.readouterr().out
    assert "apply_patch" in out and "exec_command" in out

    # no arg -> all harnesses with headers
    assert main(["--list-agent-tools"]) == 0
    out = capsys.readouterr().out
    assert "codex" in out and "claude_code" in out and "Bash" in out

    # unknown harness -> error, exit 1
    assert main(["--list-agent-tools", "nope"]) == 1
    assert "unknown agent" in capsys.readouterr().err


def test_cli_list_provider_models_unknown(capsys):
    assert main(["--list-provider-models", "nope"]) == 1
    assert "unknown provider" in capsys.readouterr().err


def test_print_and_set_curated_roundtrip(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SCRAPE_PROVIDERS_CURATED", str(tmp_path / "curated.yaml"))

    # no config yet -> prints the built-in defaults
    assert main(["--print-curated"]) == 0
    assert "claude-opus-5-5" in capsys.readouterr().out

    # set a custom list, then print should reflect it
    custom = tmp_path / "my.yaml"
    custom.write_text("anthropic:\n- claude-opus-4-8\n")
    assert main(["--set-curated", str(custom)]) == 0
    assert "saved to" in capsys.readouterr().out

    assert main(["--print-curated"]) == 0
    out = capsys.readouterr().out
    assert "claude-opus-4-8" in out
    assert "claude-opus-5-5" not in out  # replaced the defaults


def test_set_curated_rejects_bad_shape(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SCRAPE_PROVIDERS_CURATED", str(tmp_path / "curated.yaml"))
    bad = tmp_path / "bad.yaml"
    bad.write_text("anthropic: not-a-list\n")
    assert main(["--set-curated", str(bad)]) == 1
    assert "mapping of provider" in capsys.readouterr().err


def test_cli_schema_flag(capsys):
    assert main(["--schema"]) == 0
    out = capsys.readouterr().out
    assert '"models"' in out and '"providers"' in out


def test_cli_list_providers(capsys):
    assert main(["--list-providers"]) == 0
    assert "anthropic" in capsys.readouterr().out


def test_norm_strips_annotations():
    assert _norm("Claude Opus 4.8") == "claude opus 4.8"
    assert _norm("Claude Mythos 5 (limited availability)") == "claude mythos 5"


def test_parse_pricing_table():
    html = """
    <table>
      <tr><th>Model</th><th>Base Input Tokens</th>
          <th>Cache Hits &amp; Refreshes</th><th>Output Tokens</th></tr>
      <tr><td>Claude Opus 4.8</td><td>$5 / MTok</td>
          <td>$0.50 / MTok</td><td>$25 / MTok</td></tr>
    </table>
    """
    pricing = _parse_pricing_table(html)
    opus = pricing[_norm("Claude Opus 4.8")]
    assert opus.input == 5.0
    assert opus.output == 25.0
    assert opus.extra["cache_read"] == 0.5


# Live end-to-end test; only runs when an API key is configured.
def test_anthropic_live_scrape():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        import pytest

        pytest.skip("ANTHROPIC_API_KEY not set")
    with registry.get("anthropic")() as scraper:
        provider = scraper.scrape()
    assert provider.models
    assert all(m.id for m in provider.models)
    assert [e.protocol for e in provider.endpoints] == ["messages"]


def test_fireworks_serverless_pricing_parse():
    from scrape_providers.providers.fireworks import _parse_model_page

    # The label names the order of the components; the values sit in a sibling
    # node, and every ancestor repeats both texts.
    html = """
    <html><body><h1>Kimi K2.6</h1>
    <a href="https://huggingface.co/moonshotai/Kimi-K2.6">weights</a>
    <div><div><h3>Available Serverless</h3>
      <div><div>$0.95 / $0.16 / $4.00</div>
      <div>Per 1M Tokens (input/cached input/output)</div></div>
    </div></div></body></html>
    """
    page = _parse_model_page(html)
    assert page["display_name"] == "Kimi K2.6"
    assert page["open_source"]  # HuggingFace weights link
    assert page["pricing"].input == 0.95
    assert page["pricing"].output == 4.0
    assert page["pricing"].extra["cache_read"] == 0.16


def test_fireworks_published_prices_keep_serving_modes_separate():
    from scrape_providers.providers.fireworks import _parse_catalog_pricing, _parse_pricing_doc

    base = "https://app.fireworks.ai/models/fireworks/glm-5p3"
    prices = _parse_pricing_doc(
        f"| [GLM 5.3]({base}) | $1.40 / $0.26 / $4.40 | $1.75 / $0.325 / $5.50 |\n"
        f"| [GLM 5.3 (US)]({base}) | $2.10 / $0.39 / $6.60 | — |\n"
        rf"| [GLM 5.3 Fast]({base}) | \$2.10 / \$0.39 / \$6.60 | — |"
    )
    assert len(prices) == 2
    assert prices["accounts/fireworks/models/glm-5p3"].input == 1.40
    fast = prices["accounts/fireworks/routers/glm-5p3-fast"]
    assert (fast.input, fast.extra["cache_read"], fast.output) == (2.10, 0.39, 6.60)

    import json

    models = [
        {
            "_id": "inkling",
            "slug": "fireworks/inkling",
            "pricingUnit": "million",
            "pricingInput": 1,
            "pricingOutput": 4.05,
        },
        {"_id": "unpriced", "slug": "fireworks/unpriced"},
    ]
    payload = json.dumps([1, '25:{"models":' + json.dumps(models) + "}"])
    catalog = _parse_catalog_pricing(f"<script>self.__next_f.push({payload})</script>")
    assert set(catalog) == {"accounts/fireworks/models/inkling"}
    assert catalog["accounts/fireworks/models/inkling"].output == 4.05


def test_fireworks_unlabelled_single_price_is_input():
    from scrape_providers.providers.fireworks import _parse_model_page

    # Embedding / reranking models publish one unlabelled per-1M price.
    html = "<html><body><div><div>$0.10</div><div>Per 1M Tokens</div></div></body></html>"
    pricing = _parse_model_page(html)["pricing"]
    assert pricing.input == 0.1
    assert pricing.output is None


def test_fireworks_embedding_keeps_full_label_over_single_price():
    from scrape_providers.providers.fireworks import _parse_model_page

    # The page keeps the three-component label even when only one price exists.
    html = (
        "<html><body><div><div>$0.10</div>"
        "<div>Per 1M Tokens (input/cached input/output)</div></div></body></html>"
    )
    pricing = _parse_model_page(html)["pricing"]
    assert pricing.input == 0.1
    assert pricing.output is None and not pricing.extra


def test_opencode_docs_tables_join_by_display_name():
    from scrape_providers.providers.opencode import _parse_docs

    html = """
    <html><body>
    <table>
      <tr><th>Model</th><th>Model ID</th><th>Endpoint</th></tr>
      <tr><td>GPT 5.5</td><td>gpt-5.5</td><td>https://opencode.ai/zen/v1/responses</td></tr>
      <tr><td>Kimi K2.6</td><td>kimi-k2.6</td><td>https://opencode.ai/zen/v1/chat/completions</td></tr>
      <tr><td>Big Pickle</td><td>big-pickle</td><td>https://opencode.ai/zen/v1/chat/completions</td></tr>
    </table>
    <table>
      <tr><th>Model</th><th>Input</th><th>Output</th><th>Cached Read</th><th>Cached Write</th></tr>
      <tr><td>Big Pickle</td><td>Free</td><td>Free</td><td>Free</td><td>-</td></tr>
      <tr><td>Kimi K2.6</td><td>$0.95</td><td>$4.00</td><td>$0.16</td><td>-</td></tr>
      <tr><td>GPT 5.5 (&gt; 272K tokens)</td><td>$10.00</td><td>$60.00</td><td>$1.00</td><td>-</td></tr>
      <tr><td>GPT 5.5 (&le; 272K tokens)</td><td>$5.00</td><td>$30.00</td><td>$0.50</td><td>-</td></tr>
    </table>
    </body></html>
    """
    docs = _parse_docs(html)
    assert docs["kimi-k2.6"]["display_name"] == "Kimi K2.6"
    assert docs["kimi-k2.6"]["pricing"].extra["cache_read"] == 0.16
    # tiered rows collapse to the base tier, whichever order they're listed in
    assert docs["gpt-5.5"]["pricing"].input == 5.0
    assert docs["gpt-5.5"]["pricing"].output == 30.0
    # "Free" is a real price of zero, not missing pricing
    assert docs["big-pickle"]["pricing"].input == 0.0


def test_canonical_collapses_fireworks_version_decimals():
    from scrape_providers.canonical import canonical_id

    assert canonical_id("accounts/fireworks/models/kimi-k2p6") == "kimi-k2.6"
    assert canonical_id("accounts/fireworks/models/glm-5p2") == "glm-5.2"
    # ids without a digit-p-digit run are untouched
    assert canonical_id("openai/gpt-oss-120b") == "gpt-oss-120b"


def test_canonical_collapses_anthropic_version_dashes_and_dates():
    from scrape_providers.canonical import canonical_id

    # native Anthropic ids vs OpenRouter's dotted ones, incl. dated snapshots
    assert canonical_id("claude-opus-4-8") == canonical_id("anthropic/claude-opus-4.8")
    assert canonical_id("claude-haiku-4-5-20251001") == canonical_id("anthropic/claude-haiku-4.5")
    assert canonical_id("claude-opus-4-5-20251101") == "claude-opus-4.5"
    # the rules are scoped to claude- ids: nothing else loses its dashes or date
    assert canonical_id("meta/muse-spark-1.1") == "muse-spark-1.1"
    assert canonical_id("mistralai/mistral-small-2603") == "mistral-small-2603"
    assert canonical_id("google/gemma-4-26b-a4b-it") == "gemma-4-26b-a4b-it"


# Live end-to-end tests; only run when an API key is configured.
def test_fireworks_live_scrape():
    if not os.environ.get("FIREWORKS_API_KEY"):
        pytest.skip("FIREWORKS_API_KEY not set")
    with registry.get("fireworks")() as scraper:
        provider = scraper.scrape()
    assert provider.models
    assert [e.protocol for e in provider.endpoints] == ["chat_completions", "responses", "messages"]
    # every non-router model has a public page, hence a display name and price
    served = [m for m in provider.models if "/models/" in m.id and m.pricing]
    assert served and all(m.display_name for m in served)


def test_anthropic_two_row_header_pricing_table():
    from scrape_providers.providers.anthropic import _parse_pricing_table

    html = """
    <table>
      <tr><th>Model</th><th>Base tokens</th><th>Prompt caching</th></tr>
      <tr><th>Name</th><th>Input</th><th>Output</th><th>5m writes</th><th>1h writes</th>
          <th>Hits and refreshes</th></tr>
      <tr><td><a>Claude Fable 5.1</a><span>For demanding reasoning</span></td>
          <td>$10/MTok</td><td>$50/ MTok</td><td>$12.50/ MTok</td><td>$20/ MTok</td>
          <td>$0.25/ MTok</td></tr>
      <tr><td rowspan="2"><a>Claude Haiku 5.5</a></td><td>$0.10/ MTokfor prompts up to 100K</td>
          <td>$0.50/ MTok</td><td>$0.125/ MTok</td><td>$0.20/ MTok</td><td>$0.01/ MTok</td></tr>
      <tr><td>$0.50/ MTokfor prompts over 100K</td><td>$2.50/ MTok</td><td>$0.625/ MTok</td>
          <td>$1/ MTok</td><td>$0.05/ MTok</td></tr>
      <tr><td>Claude Opus 4.1\ue0f0</td><td>$15/ MTok</td><td>$75/ MTok</td><td>$18.75/ MTok</td>
          <td>$30/ MTok</td><td>$1.50/ MTok</td></tr>
    </table>"""
    table = _parse_pricing_table(html)
    assert table["claude fable 5.1"].input == 10.0
    assert table["claude fable 5.1"].extra["cache_read"] == 0.25
    assert table["claude haiku 5.5"].input == 0.10  # base tier, not the >100K row
    assert table["claude opus 4.1"].output == 75.0  # footnote glyph stripped


def test_opencode_models_dev_entry_takes_base_tier():
    from scrape_providers.providers.opencode import _models_dev_entry

    entry = _models_dev_entry(
        {
            "name": "GPT-5.4",
            "cost": {
                "input": 2.5,
                "output": 15,
                "cache_read": 0.25,
                "tiers": [{"input": 5, "output": 22.5}],
            },
        }
    )
    assert entry["display_name"] == "GPT-5.4"
    assert (entry["pricing"].input, entry["pricing"].output) == (2.5, 15)
    assert entry["pricing"].extra == {"cache_read": 0.25}


def test_opencode_live_scrape():
    if not os.environ.get("OPENCODE_API_KEY"):
        pytest.skip("OPENCODE_API_KEY not set")
    with registry.get("opencode")() as scraper:
        provider = scraper.scrape()
    assert provider.models
    priced = [m for m in provider.models if m.pricing]
    assert len(priced) > len(provider.models) / 2  # docs cover most served ids


def test_meta_models_prose_parse():
    from scrape_providers.providers.meta import _parse_models_table

    markdown = """
## Muse Wonder

Muse Wonder takes text, image, video, audio, and PDF input, returns text, has a 1,048,576-token context window, and supports reasoning.

| Muse Wonder (`muse-wonder-1.0`) | Available |

## Muse Spark

Muse Spark comes in three versions. All take text, image, and PDF input, return text, and have a 1,048,576-token context window.

- **Muse Spark 1.3** (`muse-spark-1.3`): the latest.
- **Muse Spark 1.2** (`muse-spark-1.2`): the previous.

## Muse Image

| Model ID | Input | Output |
| `muse-image-1.0` | Text | Image |
"""
    docs = _parse_models_table(markdown)
    assert docs["muse-wonder-1.0"]["context_window"] == 1_048_576
    assert docs["muse-wonder-1.0"]["modalities"] == ["text", "image", "video", "audio", "pdf"]
    assert docs["muse-spark-1.2"]["modalities"] == ["text", "image", "pdf"]
    assert "muse-image-1.0" not in docs


def test_meta_models_spec_table_parse():
    from scrape_providers.providers.meta import _parse_models_table

    md = """
## Muse Spark

| Model ID                                             | Input                          | Output | Context window   |
| :--------------------------------------------------- | :----------------------------- | :----- | :--------------- |
| `muse-spark-1.3`, `muse-spark-1.2`, `muse-spark-1.1` | Text, image, video, audio, PDF | Text   | 1,048,576 tokens |

## Muse Image

| Model ID         | Input       | Output |
| :--------------- | :---------- | :----- |
| `muse-image-1.0` | Text, image | Image  |
"""
    got = _parse_models_table(md)
    assert set(got) == {"muse-spark-1.3", "muse-spark-1.2", "muse-spark-1.1"}  # no image model
    assert got["muse-spark-1.2"]["context_window"] == 1048576
    assert got["muse-spark-1.1"]["modalities"] == ["text", "image", "video", "audio", "pdf"]


def test_meta_pricing_picks_column_by_mode():
    from scrape_providers.providers.meta import _parse_pricing

    markdown = """
### Muse Wonder

Model: `muse-wonder-1.0`.

| Usage        | Contributor mode (per 1M tokens) | Standard mode (per 1M tokens) |
| :----------- | :---------------------------- | :------------------------------- |
| Cached input | Not available                    | $0.20                    |
| Input        | Not available                    | $4.00                    |
| Output       | Not available                    | $20.00                    |

### Muse Spark

Models: `muse-spark-1.3`, `muse-spark-1.1` in Standard mode; `muse-spark-1.3-contributor` in Contributor mode.

| Usage        | Standard mode (per 1M tokens) | Contributor mode (per 1M tokens) |
| :----------- | :---------------------------- | :------------------------------- |
| Cached input | $0.15                         | $0.002                           |
| Input        | $1.25                         | $0.10                            |
| Output       | $4.25                         | $0.20                            |

### Muse Voice Transcribe

| Usage | Price |
| :---- | :---- |
| Audio processed | $0.18 per hour |
"""
    docs = _parse_pricing(markdown)
    wonder = docs["muse-wonder-1.0"]["pricing"]
    assert (wonder.input, wonder.output, wonder.extra["cache_read"]) == (4.0, 20.0, 0.20)
    assert docs["muse-spark-1.3"]["pricing"].input == 1.25
    assert docs["muse-spark-1.1"]["pricing"].output == 4.25
    assert docs["muse-spark-1.3-contributor"]["pricing"].input == 0.10
    assert "muse-voice-transcribe-1.0" not in docs  # per-hour pricing, not per-token


def test_canonical_collapses_meta_muse_spark_ids():
    from scrape_providers.canonical import canonical_id

    # the default rule (strip vendor prefix, lowercase) is enough for Meta:
    # native ids are bare, OpenRouter's carry a "meta/" prefix.
    assert canonical_id("muse-spark-1.3") == "muse-spark-1.3"
    assert canonical_id("meta/muse-spark-1.3") == "muse-spark-1.3"


def test_meta_live_scrape():
    if not os.environ.get("META_API_KEY"):
        pytest.skip("META_API_KEY not set")
    with registry.get("meta")() as scraper:
        provider = scraper.scrape()
    assert provider.models
    assert all(m.id.startswith(("muse-spark-", "muse-wonder-")) for m in provider.models)
    assert [e.protocol for e in provider.endpoints] == ["chat_completions", "responses", "messages"]
    priced = [m for m in provider.models if m.pricing]
    assert priced and all(m.context_window for m in priced)


def test_vendor_is_authoritative_over_resellers():
    from scrape_providers.emit import build_catalog

    # A reseller cannot route a capability the vendor doesn't have, so where the
    # two disagree the vendor wins outright — its list is not widened by theirs.
    providers = [
        Provider(name="opencode", models=[Model(id="claude-opus-4-8", modalities=["text"])]),
        Provider(
            name="openrouter",
            models=[
                Model(
                    id="anthropic/claude-opus-4.8",
                    context_window=200_000,
                    max_output_tokens=32_000,
                    modalities=["text", "file"],
                    capabilities=["tools"],
                )
            ],
        ),
        Provider(
            name="anthropic",
            models=[
                Model(
                    id="claude-opus-4-8",
                    display_name="Claude Opus 4.8",
                    context_window=1_000_000,
                    max_output_tokens=128_000,
                    modalities=["text", "image"],
                    capabilities=["thinking"],
                )
            ],
        ),
    ]
    entry = next(m for m in build_catalog(providers)["models"] if m["name"] == "claude-opus-4.8")
    assert entry["display_name"] == "Claude Opus 4.8"
    assert entry["context_window"] == 1_000_000
    assert entry["max_output_tokens"] == 128_000
    assert entry["modalities"] == ["text", "image"]  # no "file" from OpenRouter
    # canonical vocabulary: Anthropic's "thinking" is `reasoning`, and
    # OpenRouter's "tools" is absent rather than merged in
    assert entry["capabilities"] == ["reasoning"]
    # ...but the resellers' claims stay visible on their own offerings
    zen, router, _ = (p["models"][0] for p in build_catalog(providers)["providers"])
    assert router["reported_capabilities"] == ["tools"]
    assert zen["reported_modalities"] == ["text"]


def test_resellers_merge_when_no_vendor_serves_the_model():
    from scrape_providers.emit import build_catalog

    # Open-weight model nobody in the catalog built: every reseller publishes a
    # partial positive set, so the strongest claim across them wins.
    providers = [
        Provider(
            name="fireworks",
            models=[
                Model(
                    id="accounts/fireworks/models/kimi-k2p6",
                    context_window=262_144,
                    modalities=["text", "image"],
                    capabilities=["function_calling"],
                    open_source=True,
                )
            ],
        ),
        Provider(
            name="openrouter",
            models=[
                Model(
                    id="moonshotai/kimi-k2.6",
                    context_window=200_000,
                    max_output_tokens=64_000,
                    modalities=["text"],
                    capabilities=["tools"],
                )
            ],
        ),
    ]
    entry = next(m for m in build_catalog(providers)["models"] if m["name"] == "kimi-k2.6")
    assert entry["context_window"] == 262_144  # widest
    assert entry["max_output_tokens"] == 64_000  # only one provider published it
    assert entry["modalities"] == ["text", "image"]
    # two providers' words for one ability collapse to a single canonical term
    assert entry["capabilities"] == ["tool_calling"]
    assert entry["open_source"]


def test_open_source_is_or_even_against_the_vendor():
    from scrape_providers.emit import build_catalog

    # openai doesn't flag gpt-oss as open-weight; False there is an unset default,
    # not a claim that the weights are closed, so a reseller may still say so.
    providers = [
        Provider(name="openai", models=[Model(id="gpt-oss-120b")]),
        Provider(
            name="fireworks",
            models=[Model(id="accounts/fireworks/models/gpt-oss-120b", open_source=True)],
        ),
    ]
    entry = next(m for m in build_catalog(providers)["models"] if m["name"] == "gpt-oss-120b")
    assert entry["open_source"]


def test_vendor_naming_wins_over_resellers():
    from scrape_providers.emit import build_catalog

    # Scrape order puts the resellers first; the vendor's name must still win.
    providers = [
        Provider(name="opencode", models=[Model(id="gpt-oss-120b", display_name="gpt oss 120b")]),
        Provider(
            name="openrouter",
            models=[Model(id="openai/gpt-oss-120b", display_name="OpenAI: gpt-oss-120b")],
        ),
        Provider(
            name="fireworks",
            models=[
                Model(
                    id="accounts/fireworks/models/gpt-oss-120b",
                    display_name="OpenAI gpt-oss-120b",
                )
            ],
        ),
        Provider(name="openai", models=[Model(id="gpt-oss-120b", display_name="gpt-oss-120b")]),
    ]
    entry = next(m for m in build_catalog(providers)["models"] if m["name"] == "gpt-oss-120b")
    assert entry["display_name"] == "gpt-oss-120b"  # first-party openai, not a reseller

    # With no first-party provider serving it, the nearest reseller names it —
    # a plain name ahead of OpenRouter's "Vendor: Model" label.
    resellers = [p for p in providers if p.name in ("opencode", "openrouter")]
    entry = next(m for m in build_catalog(resellers)["models"] if m["name"] == "gpt-oss-120b")
    assert entry["display_name"] == "gpt oss 120b"


def test_offering_carries_what_that_provider_reported():
    from scrape_providers.emit import build_catalog

    # The union under `models` says what the model can do; each offering says
    # what that provider published for it, which is not the same thing.
    providers = [
        Provider(
            name="anthropic",
            models=[
                Model(
                    id="claude-opus-4-8",
                    modalities=["text", "pdf"],
                    capabilities=["citations", "thinking"],
                )
            ],
        ),
        Provider(
            name="opencode",
            models=[Model(id="claude-opus-4-8", modalities=["text"])],
        ),
    ]
    catalog = build_catalog(providers)
    entry = next(m for m in catalog["models"] if m["name"] == "claude-opus-4.8")
    anthropic, zen = (p["models"][0] for p in catalog["providers"])

    assert entry["capabilities"] == ["reasoning", "citations"]  # canonicalized
    assert anthropic["reported_capabilities"] == ["citations", "thinking"]
    assert anthropic["reported_modalities"] == ["text", "pdf"]
    # a gateway that publishes nothing reports nothing — pruned, not "unsupported"
    assert zen["reported_capabilities"] == []
    assert zen["reported_modalities"] == ["text"]
    offering = yaml.safe_load(to_yaml(providers))["providers"][1]["models"][0]
    assert "reported_capabilities" not in offering


def test_size_moniker_is_never_dropped_from_a_name():
    from scrape_providers.emit import build_catalog

    # gpt-oss-20b and gpt-oss-120b differ only by size, so a name that drops it
    # beats neither — even when it comes from the model's own vendor.
    providers = [
        Provider(name="openai", models=[Model(id="gpt-oss-120b", display_name="gpt-oss")]),
        Provider(
            name="opencode",
            models=[Model(id="gpt-oss-120b", display_name="GPT OSS 120B")],
        ),
    ]
    catalog = build_catalog(providers)
    entry = next(m for m in catalog["models"] if m["name"] == "gpt-oss-120b")
    assert entry["display_name"] == "GPT OSS 120B"

    # ...but the vendor still wins whenever both names carry the size.
    providers[0].models[0].display_name = "gpt-oss-120b"
    catalog = build_catalog(providers)
    entry = next(m for m in catalog["models"] if m["name"] == "gpt-oss-120b")
    assert entry["display_name"] == "gpt-oss-120b"

    # the two sizes stay separate models, whatever they are called
    both = build_catalog(
        [Provider(name="openai", models=[Model(id="gpt-oss-20b"), Model(id="gpt-oss-120b")])]
    )
    assert [m["name"] for m in both["models"]] == ["gpt-oss-120b", "gpt-oss-20b"]


def _select_fixture():
    from scrape_providers.emit import pruned_catalog

    return pruned_catalog(
        [
            Provider(
                name="demo",
                root_url="https://demo.test",
                endpoints=[Endpoint(protocol="chat_completions", endpoint="/x")],
                models=[Model(id="m1", display_name="M1", context_window=1000)],
            )
        ],
        include_agents=True,
    )


def test_select_path_addresses_sections_and_named_entries():
    from scrape_providers.emit import select_path

    catalog = _select_fixture()
    # the whole catalog, however the caller spells "no path"
    assert select_path(catalog, "") == catalog
    assert select_path(catalog, "/") == catalog
    # a section, with and without a trailing slash
    assert select_path(catalog, "models") == catalog["models"]
    assert select_path(catalog, "models/") == catalog["models"]
    # lists are indexed by entry name, not position
    assert select_path(catalog, "models/m1")["display_name"] == "M1"
    assert select_path(catalog, "providers/demo")["root_url"] == "https://demo.test"
    # and descent continues into leaves of any type
    assert select_path(catalog, "models/m1/context_window") == 1000
    assert select_path(catalog, "agents/codex/protocol") == "responses"


def test_select_path_reports_the_alternatives():
    from scrape_providers.emit import select_path

    catalog = _select_fixture()
    with pytest.raises(KeyError) as exc:
        select_path(catalog, "providers/nope")
    # the message names where it failed and what was there instead
    assert "no 'nope' under providers" in exc.value.args[0]
    assert "demo" in exc.value.args[0]

    with pytest.raises(KeyError) as exc:
        select_path(catalog, "nope")
    assert "<root>" in exc.value.args[0]
    assert "models" in exc.value.args[0]


def test_cli_select_needs_no_provider_for_agents(capsys, monkeypatch):
    def fail(name):
        raise AssertionError(f"scraped {name!r} for an agents-only selection")

    monkeypatch.setattr(registry, "get", fail)
    assert main(["--select", "agents/codex/protocol"]) == 0
    # a leaf string prints verbatim, not as quoted YAML
    assert capsys.readouterr().out == "responses\n"


def test_cli_select_rejects_markdown(capsys):
    assert main(["--select", "models", "-f", "markdown"]) == 1
    assert "cannot render" in capsys.readouterr().err


def test_capability_vocabulary_collapses_provider_words():
    from scrape_providers.capabilities import normalize_capabilities, normalize_modalities

    # Four providers, four words, one ability.
    for term in ("tools", "tool_calls", "function_calling"):
        assert normalize_capabilities([term])[0] == ["tool_calling"]
    # Anthropic's `thinking` and OpenRouter's `include_reasoning` are `reasoning`.
    caps, unknown = normalize_capabilities(["thinking", "include_reasoning", "reasoning"])
    assert caps == ["reasoning"] and unknown == []
    # `top_logprobs` is meaningless without `logprobs`, so both are one ability.
    assert normalize_capabilities(["top_logprobs"])[0] == ["logprobs"]
    # A schema guarantee is strictly stronger than "valid JSON": kept apart.
    assert normalize_capabilities(["structured_outputs", "response_format"])[0] == [
        "structured_outputs",
        "json_mode",
    ]
    # OpenRouter's document modality is Anthropic's pdf.
    assert normalize_modalities(["file"])[0] == ["pdf"]
    # Emission order is the declared one, not input order or alphabetical.
    assert normalize_capabilities(["batch", "tools"])[0] == ["tool_calling", "batch"]


def test_request_knobs_are_not_capabilities():
    from scrape_providers.capabilities import normalize_capabilities

    # Sampling/length knobs tune an ability every model has; `tool_choice`
    # steers tool use that `tool_calling` already covers; `anthropic_api` is a
    # wire protocol, recorded on the provider's endpoints instead.
    knobs = [
        "temperature",
        "top_p",
        "top_k",
        "top_a",
        "min_p",
        "seed",
        "stop",
        "max_tokens",
        "max_completion_tokens",
        "logit_bias",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "verbosity",
        "tool_choice",
        "anthropic_api",
    ]
    caps, unknown = normalize_capabilities(knobs)
    # dropped deliberately: neither emitted nor reported as unclassified
    assert caps == [] and unknown == []


def test_unknown_terms_are_reported_not_silently_dropped():
    from scrape_providers.capabilities import normalize_capabilities

    caps, unknown = normalize_capabilities(["tools", "brand_new_knob"])
    assert caps == ["tool_calling"]
    assert unknown == ["brand_new_knob"]


def test_merged_model_speaks_the_vocabulary_but_offerings_do_not(capsys):
    from scrape_providers.emit import build_catalog

    providers = [
        Provider(
            name="openrouter",
            models=[
                Model(
                    id="moonshotai/kimi-k3",
                    modalities=["text", "file"],
                    capabilities=["tools", "temperature", "include_reasoning", "wat"],
                )
            ],
        )
    ]
    catalog = build_catalog(providers)
    entry = next(m for m in catalog["models"] if m["name"] == "kimi-k3")
    assert entry["modalities"] == ["text", "pdf"]
    assert entry["capabilities"] == ["tool_calling", "reasoning"]
    # the provider's own words survive verbatim on its offering — normalizing
    # them would destroy the evidence they exist to preserve
    offering = catalog["providers"][0]["models"][0]
    assert offering["reported_modalities"] == ["text", "file"]
    assert offering["reported_capabilities"] == ["tools", "temperature", "include_reasoning", "wat"]
    assert "wat" in capsys.readouterr().err


def test_schema_enums_match_the_vocabulary():
    from scrape_providers import capabilities
    from scrape_providers import schema as schema_mod

    props = schema_mod.load_schema()["$defs"]["modelCapabilities"]["properties"]
    # the schema and the vocabulary must not drift apart
    assert tuple(props["modalities"]["items"]["enum"]) == capabilities.MODALITIES
    assert tuple(props["capabilities"]["items"]["enum"]) == capabilities.CAPABILITIES

    # Personas are a controlled vocabulary too: the schema mirrors them as the
    # keys of a closed (`additionalProperties: false`) object, so a persona added
    # to `PERSONAS` and not to the schema would fail validation at emit time.
    from scrape_providers.personas import PERSONAS

    personas = schema_mod.load_schema()["$defs"]["provider"]["properties"]["personas"]
    assert tuple(personas["properties"]) == PERSONAS
    assert personas["additionalProperties"] is False


def test_nvidia_model_normalization():
    from scrape_providers.providers.nvidia import _model

    m = _model(
        "deepseek-ai/deepseek-v4.1-flash",
        {
            "name": "DeepSeek V4.1 Flash",
            "tool_call": True,
            "reasoning": True,
            "structured_output": True,
            "open_weights": True,
            "release_date": "2026-09-10",
            "modalities": {"input": ["text", "image"], "output": ["text"]},
            "limit": {"context": 1000000, "output": 384000},
            "cost": {"input": 0, "output": 0},
        },
    )
    assert m.context_window == 1000000 and m.open_source
    assert m.modalities == ["text", "image"]
    assert m.capabilities == ["function_calling", "structured_outputs", "reasoning"]
    assert m.pricing.input == 0 and m.introduced.isoformat() == "2026-09-10"
    # ids models.dev doesn't know are emitted without metadata but still free
    bare = _model("acme/new-model", {})
    assert bare.pricing.input == 0 and bare.modalities == ["text"]


def test_openrouter_rankings_resolve_to_served_ids():
    from scrape_providers import popularity

    html = (
        '{\\"date\\":\\"2026-11-05\\",\\"model_permaslug\\":\\"a/x-20260101\\",'
        '\\"variant\\":\\"standard\\",\\"total_completion_tokens\\":10,'
        '\\"total_prompt_tokens\\":90}'
        '{\\"date\\":\\"2026-11-05\\",\\"model_permaslug\\":\\"b/y-20260102\\",'
        '\\"variant\\":\\"free\\",\\"total_completion_tokens\\":500,'
        '\\"total_prompt_tokens\\":500}'
        '{\\"date\\":\\"2026-11-05\\",\\"model_permaslug\\":\\"c/gone-20260103\\",'
        '\\"variant\\":\\"standard\\",\\"total_completion_tokens\\":1,'
        '\\"total_prompt_tokens\\":1}'
    )
    rows = popularity.parse_rankings(html)
    assert [r[0] for r in rows] == ["b/y-20260102", "a/x-20260101", "c/gone-20260103"]
    ids = ["a/x:batch", "a/x", "b/y", "b/y:free"]
    slugs = {
        "a/x:batch": "a/x-20260101",
        "a/x": "a/x-20260101",
        "b/y": "b/y-20260102",
        "b/y:free": "b/y-20260102",
    }
    # the row's variant picks the id: `free` -> the :free twin, else the bare id
    assert popularity.resolve(rows, ids, slugs) == ["b/y:free", "a/x"]


def test_auto_curate_popular_first_then_newest():
    from scrape_providers.curation import auto_curate

    def offer(i, cid=None):
        return {"provider_model_id": i, "canonical_id": cid or i}

    catalog = {
        "models": [
            {"name": "old", "introduced": "2025-01-01"},
            {"name": "mid", "introduced": "2026-01-01"},
            {"name": "new", "introduced": "2026-06-01"},
            {"name": "undated"},
        ],
        "providers": [
            {
                "name": "p",
                "models": [
                    offer("old"),
                    offer("mid"),
                    offer("new"),
                    offer("undated"),
                    offer("new:batch", "new"),
                ],
            }
        ],
    }
    # recency alone: newest first, undated last, :batch of a served id is not a model
    assert auto_curate(catalog, limit=3) == {"p": ["mid", "new", "old"]}
    # popular ids come first and count toward the limit
    assert auto_curate(catalog, limit=2, popular={"p": ["undated"]}) == {"p": ["new", "undated"]}


def test_list_models_groups_sorted_ids_under_provider_headers(monkeypatch):
    from scrape_providers import cli

    provs = [
        Provider(name="b", models=[Model(id="z"), Model(id="a")]),
        Provider(name="a", models=[Model(id="m")]),
    ]
    monkeypatch.setattr(cli, "_scrape_all", lambda names: provs)
    assert cli._list_models(["a", "b"], curated=False) == "# a\nm\n# b\na\nz\n"
