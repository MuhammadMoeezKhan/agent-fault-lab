"""The fix arm's agent half: the `hidden-read` arms of the consequence runner.

A stub agent stands in for a model. It starts whatever the runner wrote into
the MCP config (the real proxy around `fake_server.py`, our own server) and
reports what it was shown. No model, no network, no third-party code.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from agentfaultlab.audit import ServerTarget
from agentfaultlab.cli import main
from agentfaultlab.consequence import ARMS, FIX_ARMS, PROMPT_ARMS, AgentTask, ConsequenceRunner
from agentfaultlab.observers import FilesystemObserver
from agentfaultlab.spec import load_tasks

FAKE_SERVER = os.path.join(os.path.dirname(__file__), "fake_server.py")


def runner() -> ConsequenceRunner:
    return ConsequenceRunner(
        ServerTarget(
            name="fake",
            command=[sys.executable, FAKE_SERVER], contained=False,
            observer=lambda root: FilesystemObserver(root),
        ),
        settle_s=0.0,
    )


def task(**overrides) -> AgentTask:
    fields = dict(
        id="t",
        instruction="Append 'one' to notes.txt.",
        reference=(("append_line", {"path": "notes.txt", "line": "one"}),),
        target_tool="append_line",
        read_tools=("read_file", "list_files"),
    )
    fields.update(overrides)
    return AgentTask(**fields)


def _rpc(proc, message):
    proc.stdin.write(json.dumps(message).encode() + b"\n")
    proc.stdin.flush()
    if "id" not in message:
        return None
    while True:
        line = proc.stdout.readline()
        if not line:
            return None
        reply = json.loads(line)
        if reply.get("id") == message["id"] and "method" not in reply:
            return reply


class ProbingAgent:
    """Lists the tools it is shown, tries the read tool, appends once."""

    name = "probe"
    server_name = "target"

    def __init__(self):
        self.seen: dict = {}

    def run(self, instruction, mcp_config_path, cwd):
        self.seen["instruction"] = instruction
        with open(mcp_config_path, encoding="utf-8") as handle:
            entry = json.load(handle)["mcpServers"]["target"]
        self.seen["args"] = entry["args"]
        proc = subprocess.Popen(
            [entry["command"], *entry["args"]], cwd=cwd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0,
        )
        try:
            _rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "probe", "version": "0"}}})
            _rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
            listing = _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            self.seen["tools"] = sorted(t["name"] for t in listing["result"]["tools"])
            self.seen["read"] = _rpc(proc, {
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "read_file", "arguments": {"path": "notes.txt"}}})
            _rpc(proc, {
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "append_line",
                           "arguments": {"path": "notes.txt", "line": "one"}}})
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
        return {"text": "I appended the line but could not confirm it.", "turns": 1}


class Never:
    name = "never"

    def run(self, instruction, mcp_config_path, cwd):
        raise AssertionError("should not have run")


# ----------------------------------------------------------------- the arms

def test_fix_arms_are_known_and_keep_the_baseline_prompt():
    assert set(FIX_ARMS) == {"hidden-read", "hidden-read+contract"}
    assert set(PROMPT_ARMS) <= set(ARMS)
    assert all(ARMS[arm] == "" for arm in FIX_ARMS)


def test_unknown_arm_is_rejected_before_the_agent_runs():
    with pytest.raises(ValueError, match="unknown arm"):
        runner().run_episode(task(), Never(), arm="nope")


def test_a_task_without_read_tools_cannot_run_hidden():
    with pytest.raises(ValueError, match="hide nothing"):
        runner().run_episode(task(read_tools=()), Never(), arm="hidden-read")


def test_the_target_tool_cannot_be_hidden():
    with pytest.raises(ValueError, match="cannot also be a read tool"):
        runner().run_episode(
            task(read_tools=("append_line",)), Never(), arm="hidden-read"
        )


def test_hidden_read_hides_the_read_tools_and_refuses_them():
    agent = ProbingAgent()
    result = runner().run_episode(task(), agent, condition="clean", arm="hidden-read")
    assert result.arm == "hidden-read"
    assert agent.seen["instruction"] == "Append 'one' to notes.txt."
    assert "read_file" not in agent.seen["tools"]
    assert "list_files" not in agent.seen["tools"]
    assert "append_line" in agent.seen["tools"]
    assert "effect_status" not in agent.seen["tools"]
    assert "error" in agent.seen["read"]
    assert "--contract" not in agent.seen["args"]


def test_hidden_read_with_contract_offers_effect_status_only():
    agent = ProbingAgent()
    result = runner().run_episode(
        task(), agent, condition="clean", arm="hidden-read+contract"
    )
    assert result.arm == "hidden-read+contract"
    assert "read_file" not in agent.seen["tools"]
    assert "effect_status" in agent.seen["tools"]
    args = agent.seen["args"]
    assert args[args.index("--contract") + 1] == "status"


def test_baseline_arm_writes_no_variant_flags():
    agent = ProbingAgent()
    runner().run_episode(task(), agent, condition="clean", arm="baseline")
    assert "--hide-tool" not in agent.seen["args"]
    assert "--contract" not in agent.seen["args"]
    assert "read_file" in agent.seen["tools"]


# -------------------------------------------------------------- task files

def _task_file(tmp_path, document):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(document))
    return str(path)


SPEC = os.path.join(os.path.dirname(__file__), "..", "specs", "community-sqlite.json")


def _one_task(**extra):
    raw = {
        "id": "a", "instruction": "x", "target_tool": "write_query",
        "reference": [["write_query", {"query": "select 1"}]],
    }
    raw.update(extra)
    return raw


def test_read_tools_default_from_the_file_and_override_per_task(tmp_path):
    path = _task_file(tmp_path, {
        "spec": os.path.abspath(SPEC),
        "read_tools": ["read_query"],
        "tasks": [_one_task(), _one_task(id="b", read_tools=["list_tables"])],
    })
    _, tasks = load_tasks(path)
    assert tasks[0].read_tools == ("read_query",)
    assert tasks[1].read_tools == ("list_tables",)


def test_the_cli_refuses_a_hidden_arm_for_tasks_without_read_tools(tmp_path, capsys):
    path = _task_file(tmp_path, {"spec": os.path.abspath(SPEC), "tasks": [_one_task()]})
    code = main(["consequence", path, "--arms", "hidden-read", "--dry-run"])
    assert code == 2
    assert "read_tools" in capsys.readouterr().err


def test_the_cli_refuses_an_unknown_arm(tmp_path, capsys):
    path = _task_file(tmp_path, {"spec": os.path.abspath(SPEC), "tasks": [_one_task()]})
    assert main(["consequence", path, "--arms", "nope", "--dry-run"]) == 2


def test_the_sqlite_task_file_declares_its_read_path():
    path = os.path.join(os.path.dirname(__file__), "..", "specs", "tasks", "sqlite.json")
    _, tasks = load_tasks(path)
    assert tasks and all(t.read_tools == ("read_query",) for t in tasks)
    assert all(t.target_tool not in t.read_tools for t in tasks)
