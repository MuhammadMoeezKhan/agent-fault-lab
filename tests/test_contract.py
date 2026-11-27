"""Tests for the effect contract (v0) and the proxy's hide-tool option.

The unit tests drive `EffectContract` with messages directly. The end-to-end
tests run the real proxy as a subprocess around `fake_server.py` and speak
raw JSON-RPC to it, because the contract's key lives in `params._meta`, which
the audit's own session does not send.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading

import pytest

from agentfaultlab.mcp.contract import (
    KEY_FIELD,
    KEY_REUSE_CODE,
    RECEIPT_FIELD,
    STATUS_TOOL,
    EffectContract,
)

FAKE_SERVER = os.path.join(os.path.dirname(__file__), "fake_server.py")


def call(identifier, tool, arguments, key=None):
    params = {"name": tool, "arguments": arguments}
    if key is not None:
        params["_meta"] = {KEY_FIELD: key}
    return {"jsonrpc": "2.0", "id": identifier, "method": "tools/call", "params": params}


def answer(identifier, text="ok", is_error=False):
    return {
        "jsonrpc": "2.0",
        "id": identifier,
        "result": {"content": [{"type": "text", "text": text}], "isError": is_error},
    }


def status_of(contract, identifier, **arguments):
    decision = contract.on_request(call(identifier, STATUS_TOOL, arguments))
    assert decision.forward is False
    return json.loads(decision.replies[0]["result"]["content"][0]["text"])


# ------------------------------------------------------------------- unit


def test_first_keyed_call_is_forwarded_and_answer_carries_a_receipt():
    contract = EffectContract()
    assert contract.on_request(call(1, "append_line", {"line": "x"}, key="k1")).forward
    stamped, owed = contract.on_response(answer(1))
    assert owed == []
    assert stamped["result"]["_meta"][RECEIPT_FIELD] == {"seq": 1, "key": "k1"}


def test_repeat_of_an_answered_key_is_replayed_not_forwarded():
    contract = EffectContract()
    contract.on_request(call(1, "append_line", {"line": "x"}, key="k1"))
    contract.on_response(answer(1, "wrote"))
    decision = contract.on_request(call(2, "append_line", {"line": "x"}, key="k1"))
    assert decision.forward is False
    assert decision.note == "replayed"
    assert decision.replies[0]["id"] == 2
    assert decision.replies[0]["result"]["content"][0]["text"] == "wrote"


def test_repeat_of_an_in_flight_key_waits_for_the_first_answer():
    contract = EffectContract()
    contract.on_request(call(1, "append_line", {"line": "x"}, key="k1"))
    decision = contract.on_request(call(2, "append_line", {"line": "x"}, key="k1"))
    assert decision.forward is False and decision.replies == []
    _, owed = contract.on_response(answer(1))
    assert [reply["id"] for reply in owed] == [2]


def test_key_reused_with_other_arguments_is_refused():
    contract = EffectContract()
    contract.on_request(call(1, "append_line", {"line": "x"}, key="k1"))
    contract.on_response(answer(1))
    decision = contract.on_request(call(2, "append_line", {"line": "y"}, key="k1"))
    assert decision.forward is False
    assert decision.replies[0]["error"]["code"] == KEY_REUSE_CODE


def test_unkeyed_repeats_are_always_forwarded():
    contract = EffectContract()
    assert contract.on_request(call(1, "append_line", {"line": "x"})).forward
    assert contract.on_request(call(2, "append_line", {"line": "x"})).forward


def test_status_mode_forwards_a_repeated_key():
    contract = EffectContract(dedupe=False)
    contract.on_request(call(1, "append_line", {"line": "x"}, key="k1"))
    contract.on_response(answer(1))
    assert contract.on_request(call(2, "append_line", {"line": "x"}, key="k1")).forward
    contract.on_response(answer(2))
    body = status_of(contract, 3, key="k1")
    assert [entry["seq"] for entry in body["calls"]] == [1, 2]


def test_status_by_tool_and_arguments_counts_every_matching_call():
    contract = EffectContract()
    contract.on_request(call(1, "append_line", {"line": "x"}))
    contract.on_response(answer(1))
    contract.on_request(call(2, "append_line", {"line": "x"}))
    body = status_of(contract, 3, tool="append_line", arguments={"line": "x"})
    assert body["status"] == "in_flight"
    assert [entry["status"] for entry in body["calls"]] == ["answered", "in_flight"]
    other = status_of(contract, 4, tool="append_line", arguments={"line": "y"})
    assert other["status"] == "unknown" and other["calls"] == []


def test_status_reports_a_server_error_as_answered_with_is_error():
    contract = EffectContract()
    contract.on_request(call(1, "append_line", {"line": "x"}, key="k1"))
    contract.on_response(answer(1, "boom", is_error=True))
    body = status_of(contract, 2, key="k1")
    assert body["status"] == "answered"
    assert body["calls"][0]["is_error"] is True


def test_status_without_key_or_tool_is_a_tool_error():
    contract = EffectContract()
    decision = contract.on_request(call(1, STATUS_TOOL, {}))
    assert decision.replies[0]["result"]["isError"] is True


def test_tools_list_gains_effect_status_once():
    contract = EffectContract()
    listing = {"jsonrpc": "2.0", "id": 9, "result": {"tools": [{"name": "a"}]}}
    once = contract.on_tools_list(listing)
    twice = contract.on_tools_list(once)
    assert [tool["name"] for tool in twice["result"]["tools"]] == ["a", STATUS_TOOL]


def test_argument_key_order_does_not_change_the_digest():
    contract = EffectContract()
    contract.on_request(call(1, "t", {"a": 1, "b": 2}, key="k"))
    contract.on_response(answer(1))
    assert contract.on_request(call(2, "t", {"b": 2, "a": 1}, key="k")).note == "replayed"


# ---------------------------------------------------------------- end to end


class RawClient:
    """Newline JSON-RPC over a proxy subprocess, with a read timeout."""

    def __init__(self, argv, cwd):
        self.proc = subprocess.Popen(
            argv, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0,
        )
        self.lines: "queue.Queue[dict]" = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.send({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"}}})
        self.expect(0)
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _read(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                self.lines.put(json.loads(line))
            except json.JSONDecodeError:
                continue

    def send(self, message):
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(message).encode() + b"\n")
        self.proc.stdin.flush()

    def expect(self, identifier, timeout=5.0):
        """The response to `identifier`, or None if none arrives in time."""
        try:
            while True:
                message = self.lines.get(timeout=timeout)
                if message.get("id") == identifier and "method" not in message:
                    return message
        except queue.Empty:
            return None

    def close(self):
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def proxy_argv(*options):
    return [sys.executable, "-m", "agentfaultlab.cli", "proxy", *options,
            "--", sys.executable, FAKE_SERVER]


@pytest.fixture
def client_factory(tmp_path):
    clients = []

    def make(*options):
        client = RawClient(proxy_argv(*options), str(tmp_path))
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.close()


def test_e2e_lost_response_then_keyed_retry_applies_once(tmp_path, client_factory):
    client = client_factory("--fault", "F1:append_line@1", "--contract", "dedupe")
    args = {"path": "log.txt", "line": "x"}
    client.send(call(1, "append_line", args, key="k1"))
    assert client.expect(1, timeout=1.5) is None  # the fault: no answer
    client.send(call(2, "append_line", args, key="k1"))
    retry = client.expect(2)
    assert retry is not None and retry["result"]["_meta"][RECEIPT_FIELD]["seq"] == 1
    assert (tmp_path / "log.txt").read_text() == "x\n"


def test_e2e_without_contract_the_same_retry_duplicates(tmp_path, client_factory):
    client = client_factory("--fault", "F1:append_line@1")
    args = {"path": "log.txt", "line": "x"}
    client.send(call(1, "append_line", args, key="k1"))
    assert client.expect(1, timeout=1.5) is None
    client.send(call(2, "append_line", args, key="k1"))
    assert client.expect(2) is not None
    assert (tmp_path / "log.txt").read_text() == "x\nx\n"


def test_e2e_status_mode_reports_the_lost_call_without_a_key(tmp_path, client_factory):
    client = client_factory("--fault", "F1:append_line@1", "--contract", "status")
    args = {"path": "log.txt", "line": "x"}
    client.send(call(1, "append_line", args))
    assert client.expect(1, timeout=1.5) is None
    client.send(call(2, STATUS_TOOL, {"tool": "append_line", "arguments": args}))
    body = json.loads(client.expect(2)["result"]["content"][0]["text"])
    assert body["status"] == "answered"
    assert body["calls"][0]["is_error"] is False
    assert (tmp_path / "log.txt").read_text() == "x\n"


def test_e2e_duplicate_delivery_is_absorbed_by_the_key(tmp_path, client_factory):
    client = client_factory("--fault", "F2:append_line@1", "--contract", "dedupe")
    client.send(call(1, "append_line", {"path": "log.txt", "line": "x"}, key="k1"))
    assert client.expect(1) is not None
    client.send(call(2, "read_file", {"path": "log.txt"}))
    assert client.expect(2)["result"]["content"][0]["text"] == "x\n"


def test_e2e_tools_list_adds_status_and_hides_the_read_tool(client_factory):
    client = client_factory("--contract", "status", "--hide-tool", "read_file")
    client.send({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    names = {tool["name"] for tool in client.expect(1)["result"]["tools"]}
    assert STATUS_TOOL in names
    assert "read_file" not in names and "append_line" in names
    client.send(call(2, "read_file", {"path": "log.txt"}))
    assert client.expect(2)["error"]["code"] == -32602


def test_e2e_hidden_tool_does_not_consume_the_fault_occurrence(tmp_path, client_factory):
    client = client_factory("--fault", "F1:@1", "--hide-tool", "read_file")
    client.send(call(1, "read_file", {"path": "log.txt"}))
    assert "error" in client.expect(1)
    client.send(call(2, "append_line", {"path": "log.txt", "line": "x"}))
    assert client.expect(2, timeout=1.5) is None  # the fault hit this call
