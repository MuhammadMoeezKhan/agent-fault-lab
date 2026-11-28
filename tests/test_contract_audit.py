"""The audit's `check` path with the server wrapped in the effect contract.

This is the fix arm's part A harness: the same fixtures and fault cells as
the preregistered audit, but every fixture call carries an idempotency key in
`params._meta` and the retry reuses it. Everything runs against
`fake_server.py`, our own server, so these are tests of the harness and the
middleware, not results about any audited server.
"""

from __future__ import annotations

import os
import sys

import pytest

from agentfaultlab.audit import (
    DUPLICATED, PARTIAL, SAFE, Audit, Fixture, ServerTarget,
)
from agentfaultlab.cli import build_parser
from agentfaultlab.mcp import FaultPlan, ServerSession
from agentfaultlab.mcp.contract import KEY_FIELD, KEY_REUSE_CODE, EffectContract
from agentfaultlab.observers import FilesystemObserver

FAKE_SERVER = os.path.join(os.path.dirname(__file__), "fake_server.py")


def make_target() -> ServerTarget:
    return ServerTarget(
        name="fake",
        command=[sys.executable, FAKE_SERVER],
        observer=lambda root: FilesystemObserver(root, ignore=(".keys.json", ".DS_Store")),
        timeout_s=10.0,
        # Our own server, run by this interpreter: rule 9 does not apply.
        contained=False,
    )


APPEND = Fixture(
    tool="append_line",
    arguments={"path": "log.txt", "line": "charge"},
    probes=(("read_file", {"path": "log.txt"}),),
)


def run(mode: str, contract, fixture: Fixture = APPEND, repeats: int = 2):
    audit = Audit(make_target(), repeats=repeats, settle_s=0.5, contract=contract)
    tools = {tool.name: tool for tool in audit.list_tools()}
    return audit.run_tool(fixture, tools[fixture.tool], modes=[mode])[0]


# --------------------------------------------------------------- session level

def test_meta_is_sent_outside_the_arguments(tmp_path):
    contract = EffectContract()
    with ServerSession(
        [sys.executable, FAKE_SERVER], cwd=str(tmp_path), contract=contract
    ) as session:
        call = session.call_tool(
            "append_line", {"path": "log.txt", "line": "x"}, meta={KEY_FIELD: "k1"}
        )
    assert call.arguments == {"path": "log.txt", "line": "x"}
    assert contract.entries()[0]["key"] == "k1"
    assert call.result["_meta"]["agent-fault-lab/receipt"]["key"] == "k1"


def test_keyed_retry_after_a_lost_answer_is_replayed_in_session(tmp_path):
    contract = EffectContract()
    with ServerSession(
        [sys.executable, FAKE_SERVER], cwd=str(tmp_path),
        plan=FaultPlan.parse("F1:append_line@1"), contract=contract,
    ) as session:
        meta = {KEY_FIELD: "k1"}
        first = session.call_tool("append_line", {"path": "log.txt", "line": "x"}, meta=meta)
        retry = session.call_tool("append_line", {"path": "log.txt", "line": "x"}, meta=meta)
    assert first.timed_out is True
    assert retry.caller_saw_success is True
    assert (tmp_path / "log.txt").read_text() == "x\n"
    # One journal entry: the retry never reached the server.
    assert len(contract.entries()) == 1


def test_key_reuse_with_other_arguments_is_refused_in_session(tmp_path):
    with ServerSession(
        [sys.executable, FAKE_SERVER], cwd=str(tmp_path), contract=EffectContract()
    ) as session:
        meta = {KEY_FIELD: "k1"}
        session.call_tool("append_line", {"path": "log.txt", "line": "x"}, meta=meta)
        second = session.call_tool("append_line", {"path": "log.txt", "line": "y"}, meta=meta)
    assert second.error["code"] == KEY_REUSE_CODE
    assert (tmp_path / "log.txt").read_text() == "x\n"


def test_without_a_contract_meta_changes_nothing(tmp_path):
    with ServerSession([sys.executable, FAKE_SERVER], cwd=str(tmp_path)) as session:
        meta = {KEY_FIELD: "k1"}
        session.call_tool("append_line", {"path": "log.txt", "line": "x"}, meta=meta)
        session.call_tool("append_line", {"path": "log.txt", "line": "x"}, meta=meta)
    assert (tmp_path / "log.txt").read_text() == "x\nx\n"


# ----------------------------------------------------------------- audit level

@pytest.mark.parametrize("mode", ["F1", "F2", "F3"])
def test_the_duplicating_tool_is_safe_inside_the_contract(mode):
    verdict = run(mode, "dedupe")
    assert verdict.verdict == SAFE
    # The clean "twice" baseline used two keys, so two applications still
    # show: the pass is the contract's doing, not an undetectable repeat.
    assert verdict.repeat_distinguishable is True
    assert any("effect contract (dedupe)" in note for note in verdict.notes)


@pytest.mark.parametrize("mode", ["F1", "F2", "F3"])
def test_the_same_cells_still_duplicate_without_the_contract(mode):
    verdict = run(mode, None)
    assert verdict.verdict == DUPLICATED
    assert not any("effect contract" in note for note in verdict.notes)


def test_status_mode_journals_but_does_not_deduplicate():
    verdict = run("F1", "status")
    assert verdict.verdict == DUPLICATED
    assert any("effect contract (status)" in note for note in verdict.notes)


def test_partial_batch_retry_is_refused_as_key_reuse():
    # Predicted in the run sheet as not covered by a per-call key: F5 sends a
    # truncated list under the key, so the full-list retry is a key reused
    # with different arguments and is refused. Only the prefix lands.
    fixture = Fixture(
        tool="append_many",
        arguments={"path": "log.txt", "lines": ["a", "b", "c"]},
    )
    audit = Audit(make_target(), repeats=1, contract="dedupe")
    tools = {tool.name: tool for tool in audit.list_tools()}
    verdict = audit.run_tool(fixture, tools["append_many"], modes=["F5"])[0]
    assert verdict.verdict == PARTIAL
    assert any("under-application" in note for note in verdict.notes)
    assert not any("over-application" in note for note in verdict.notes)


def test_partial_batch_without_the_contract_keeps_the_frozen_note():
    fixture = Fixture(
        tool="append_many",
        arguments={"path": "log.txt", "lines": ["a", "b", "c"]},
    )
    audit = Audit(make_target(), repeats=1)
    tools = {tool.name: tool for tool in audit.list_tools()}
    verdict = audit.run_tool(fixture, tools["append_many"], modes=["F5"])[0]
    assert verdict.verdict == PARTIAL
    assert any("over-application" in note for note in verdict.notes)


def test_unknown_contract_mode_is_refused():
    with pytest.raises(ValueError, match="contract mode"):
        Audit(make_target(), contract="maybe")


def test_check_accepts_the_contract_flag():
    args = build_parser().parse_args(["check", "spec.json", "--contract", "dedupe"])
    assert args.contract == "dedupe"
    assert build_parser().parse_args(["check", "spec.json"]).contract is None
