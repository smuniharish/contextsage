"""Execute the offline and model-backed examples in the same way users run them."""

from __future__ import annotations

import importlib
import runpy
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage

from contextsage import ProtectedSpan

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from _langchain_shared import ScriptedChatModel

pytestmark = pytest.mark.examples
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _tool_call(name: str, arguments: dict[str, object], call_id: str) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"id": call_id, "name": name, "args": arguments, "type": "tool_call"}],
    )


SCRIPTED: dict[str, tuple[list[AIMessage], list[str]]] = {
    "live_agent": (
        [
            _tool_call("incident_report", {"incident_id": "INC-9931"}, "call-1"),
            AIMessage("The report shows a saturated connection pool."),
            AIMessage("The connection pool is exhausted while settling TX-991."),
        ],
        ["Answer:", "summarization:"],
    ),
    "deep_agent": (
        [
            _tool_call("deployment_log", {"service": "checkout"}, "call-1"),
            AIMessage("Deployment DEP-7310 failed its readiness probe."),
            AIMessage("The readiness probe timed out during deployment DEP-7310."),
        ],
        ["Answer:", "summarization:"],
    ),
    "swarm": (
        [
            _tool_call("transfer_to_investigator", {}, "handoff-1"),
            _tool_call("billing_records", {"account": "ACC-42"}, "call-2"),
            AIMessage("Billing records show invoice INV-8812 was charged twice."),
            AIMessage("Invoice INV-8812 was charged twice for account ACC-42."),
        ],
        ["Answer:", "summarization"],
    ),
}


def test_offline_examples_match_recorded_output() -> None:
    completed = subprocess.run(  # noqa: S603 - fixed interpreter and repository-owned script path
        [sys.executable, str(EXAMPLES / "verify_examples.py")],
        capture_output=True,
        check=False,
        cwd=EXAMPLES.parent,
        encoding="utf-8",
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("name", SCRIPTED, ids=list(SCRIPTED))
def test_live_examples_run_with_scripted_models(
    name: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if name == "deep_agent":
        pytest.importorskip("deepagents")
    if name == "swarm":
        pytest.importorskip("langgraph_swarm")
    replies, expected = SCRIPTED[name]
    monkeypatch.syspath_prepend(str(EXAMPLES))
    shared = importlib.import_module("_shared")
    langchain_shared = importlib.import_module("_langchain_shared")
    model = langchain_shared.scripted_chat_model(*replies)

    @asynccontextmanager
    async def chat_model() -> AsyncGenerator[ScriptedChatModel, None]:
        yield model

    monkeypatch.setattr(shared, "chat_model", chat_model)
    monkeypatch.delenv("CONTEXTSAGE_LLM_API_KEY", raising=False)
    monkeypatch.setenv("CONTEXTSAGE_LLM_INPUT_BUDGET", "128000")
    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")
    output = capsys.readouterr().out
    for text in expected:
        assert text in output


def test_custom_framework_round_trips_changed_metadata() -> None:
    example = importlib.import_module("custom_framework")
    adapter = example.ChatDictAdapter()
    native = {"role": "user", "content": "PIN=007", "contextsage_group": "billing"}
    original = adapter.to_message(native)
    assert adapter.from_message(original) is native

    protected = replace(original, protected_spans=(ProtectedSpan(0, 7),))
    rewritten = adapter.from_message(protected)
    assert rewritten is not native
    assert adapter.to_message(rewritten) == protected


def test_live_budget_requires_a_valid_explicit_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    shared = importlib.import_module("_shared")
    monkeypatch.delenv("CONTEXTSAGE_LLM_INPUT_BUDGET", raising=False)
    with pytest.raises(SystemExit, match="CONTEXTSAGE_LLM_INPUT_BUDGET"):
        shared.live_budget()
    monkeypatch.setenv("CONTEXTSAGE_LLM_INPUT_BUDGET", "invalid")
    with pytest.raises(SystemExit, match="positive input limit"):
        shared.live_budget()


async def test_live_models_close_only_their_own_async_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = importlib.import_module("_shared")
    monkeypatch.setenv("CONTEXTSAGE_LLM_API_KEY", "example-key")
    monkeypatch.setenv("CONTEXTSAGE_LLM_BASE_URL", "https://example.invalid/v1")
    async with shared.chat_model() as first:
        first_client = first.http_async_client
        assert first_client is not None
        async with shared.chat_model() as second:
            second_client = second.http_async_client
            assert second_client is not None
            assert second_client is not first_client
        assert second_client.is_closed
        assert not first_client.is_closed
    assert first_client.is_closed
