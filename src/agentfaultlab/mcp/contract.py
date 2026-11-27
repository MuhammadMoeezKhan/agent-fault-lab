"""The effect contract: a journal in front of a server, v0.

A server that keeps this contract gives its caller three things the audited
servers mostly do not:

1. **A stable key.** A `tools/call` may carry a key in
   `params._meta["agent-fault-lab/idempotency-key"]`. The key lives outside
   the tool's arguments, so a model that rewrites arguments cannot change it;
   only the client that minted it can. A second call with a key already
   answered is answered from the journal and never reaches the server. A
   second call with a key still in flight waits for the first answer instead
   of being forwarded. A key reused with different arguments is refused, as
   payment APIs refuse it, because answering it from the journal would report
   an effect the caller did not ask for.
2. **A status query.** An `effect_status` tool, added to `tools/list`, reports
   what the journal holds for a key, or for a tool name plus arguments when
   the caller has no key (the case of a client that sends none, which is
   every client measured so far).
3. **A receipt.** Every answered call carries
   `result._meta["agent-fault-lab/receipt"]`: the journal sequence number and
   the key, if any.

What the journal knows is what reached the server and what the server said.
It does not read the backend, so "answered" means the server replied, not
that the effect is in the state the caller wanted. A call that never reached
the contract (an injected success or an injected error upstream of it) is
reported as `unknown`, which is the truth from where the contract sits.

`dedupe=False` keeps the status query and the receipts and turns key replay
off, so an experiment can separate "the caller can look" from "the server
deduplicates for it".

The class does no I/O. The proxy calls it with messages and sends whatever it
returns, which keeps every decision here testable without a subprocess.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from . import jsonrpc
from .jsonrpc import Message

KEY_FIELD = "agent-fault-lab/idempotency-key"
RECEIPT_FIELD = "agent-fault-lab/receipt"
STATUS_TOOL = "effect_status"

#: JSON-RPC code for a key reused with different arguments. In the
#: implementation-defined server range, so no client mistakes it for a
#: transport error.
KEY_REUSE_CODE = -32010

STATUS_TOOL_SCHEMA: dict[str, Any] = {
    "name": STATUS_TOOL,
    "description": (
        "Report whether an earlier tool call reached the server and what the "
        "server answered. Give `key` if the call carried an idempotency key; "
        "otherwise give `tool` and `arguments` exactly as they were sent. "
        "Statuses: `answered` (the server replied; see `is_error`), "
        "`in_flight` (sent, no reply yet), `unknown` (no such call reached the "
        "server). This reports what the server said, not the backend's state."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "key": {"type": "string"},
            "tool": {"type": "string"},
            "arguments": {"type": "object"},
        },
    },
    "annotations": {"readOnlyHint": True, "idempotentHint": True},
}


def arguments_digest(tool: str, arguments: Any) -> str:
    """A canonical hash of a call, so key reuse can be checked exactly."""
    canonical = json.dumps(
        {"tool": tool, "arguments": arguments}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def call_key(message: Message) -> Optional[str]:
    params = message.get("params")
    if not isinstance(params, dict):
        return None
    meta = params.get("_meta")
    if not isinstance(meta, dict):
        return None
    key = meta.get(KEY_FIELD)
    return key if isinstance(key, str) and key else None


@dataclass
class Entry:
    """One call the journal forwarded to the server."""

    seq: int
    tool: str
    digest: str
    key: Optional[str]
    request_id: Any
    response: Optional[Message] = None
    #: Client request ids answered from this entry once it is answered.
    waiters: list[Any] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "in_flight" if self.response is None else "answered"

    @property
    def is_error(self) -> Optional[bool]:
        if self.response is None:
            return None
        if "error" in self.response:
            return True
        result = self.response.get("result")
        return bool(isinstance(result, dict) and result.get("isError"))

    def describe(self) -> dict[str, Any]:
        return {"seq": self.seq, "key": self.key, "status": self.status,
                "is_error": self.is_error}


@dataclass
class Decision:
    """What the proxy does with one client message."""

    #: Forward this message to the server (possibly with a receipt pending).
    forward: bool
    #: Send these to the client now.
    replies: list[Message] = field(default_factory=list)
    #: A short label for the trace.
    note: Optional[str] = None


class EffectContract:
    """The journal. Thread safe: the proxy's two pumps both call it."""

    def __init__(self, *, dedupe: bool = True) -> None:
        self.dedupe = dedupe
        self._lock = threading.Lock()
        self._entries: list[Entry] = []
        self._by_key: dict[str, Entry] = {}
        self._by_request: dict[Any, Entry] = {}

    # ------------------------------------------------------------ client side

    def on_request(self, message: Message) -> Decision:
        """Decide what happens to one message on its way to the server."""
        tool = jsonrpc.tool_name(message)
        if tool is None:
            return Decision(forward=True)
        if tool == STATUS_TOOL:
            return Decision(forward=False, replies=[self._status_reply(message)],
                            note="status")
        params = message.get("params") or {}
        arguments = params.get("arguments") if isinstance(params, dict) else None
        digest = arguments_digest(tool, arguments if arguments is not None else {})
        key = call_key(message)
        with self._lock:
            if key is not None and self.dedupe and key in self._by_key:
                earlier = self._by_key[key]
                if earlier.digest != digest:
                    return Decision(
                        forward=False,
                        replies=[jsonrpc.error_response(
                            message.get("id"), KEY_REUSE_CODE,
                            "idempotency key reused with different arguments",
                        )],
                        note="key_reuse_refused",
                    )
                if earlier.response is None:
                    earlier.waiters.append(message.get("id"))
                    return Decision(forward=False, note="coalesced")
                return Decision(
                    forward=False,
                    replies=[self._replay(earlier, message.get("id"))],
                    note="replayed",
                )
            entry = Entry(
                seq=len(self._entries) + 1, tool=tool, digest=digest, key=key,
                request_id=message.get("id"),
            )
            self._entries.append(entry)
            if key is not None and key not in self._by_key:
                self._by_key[key] = entry
            self._by_request[entry.request_id] = entry
        return Decision(forward=True, note="journaled")

    # ------------------------------------------------------------ server side

    def on_response(self, message: Message) -> tuple[Message, list[Message]]:
        """Record a server answer.

        Returns the answer with its receipt attached, and the answers owed to
        any callers that were coalesced onto it. The proxy still applies its
        own withholding to every one of them, so a fault upstream of the
        contract behaves as it would without it.
        """
        identifier = message.get("id")
        with self._lock:
            entry = self._by_request.pop(identifier, None)
            if entry is None:
                return message, []
            stamped = self._stamp(message, entry)
            entry.response = stamped
            waiters, entry.waiters = entry.waiters, []
        return stamped, [self._replay(entry, waiter) for waiter in waiters]

    # --------------------------------------------------------------- listing

    def on_tools_list(self, message: Message) -> Message:
        """Add `effect_status` to a `tools/list` answer, once."""
        result = message.get("result")
        if not isinstance(result, dict):
            return message
        tools = result.get("tools")
        if not isinstance(tools, list):
            return message
        if any(isinstance(t, dict) and t.get("name") == STATUS_TOOL for t in tools):
            return message
        patched = dict(message)
        patched["result"] = dict(result, tools=tools + [STATUS_TOOL_SCHEMA])
        return patched

    # -------------------------------------------------------------- internals

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [entry.describe() for entry in self._entries]

    def _stamp(self, message: Message, entry: Entry) -> Message:
        receipt = {"seq": entry.seq, "key": entry.key}
        stamped = dict(message)
        result = stamped.get("result")
        if isinstance(result, dict):
            meta = dict(result.get("_meta") or {})
            meta[RECEIPT_FIELD] = receipt
            stamped["result"] = dict(result, _meta=meta)
        return stamped

    def _replay(self, entry: Entry, request_id: Any) -> Message:
        assert entry.response is not None
        replay = dict(entry.response)
        replay["id"] = request_id
        return replay

    def _status_reply(self, message: Message) -> Message:
        params = message.get("params") or {}
        arguments = params.get("arguments") if isinstance(params, dict) else None
        if not isinstance(arguments, dict):
            arguments = {}
        key = arguments.get("key")
        with self._lock:
            if isinstance(key, str) and key:
                # Every call with the key, not only the first: with dedupe off
                # a key can reach the server more than once, and that is
                # exactly what the caller is asking about.
                matches = [e for e in self._entries if e.key == key]
                query: dict[str, Any] = {"key": key}
            else:
                tool = arguments.get("tool")
                if not isinstance(tool, str) or not tool:
                    return jsonrpc.tool_result(
                        message.get("id"),
                        "effect_status needs `key`, or `tool` and `arguments`.",
                        is_error=True,
                    )
                digest = arguments_digest(tool, arguments.get("arguments") or {})
                matches = [e for e in self._entries if e.digest == digest]
                query = {"tool": tool, "arguments": arguments.get("arguments") or {}}
            calls = [entry.describe() for entry in matches]
        if not calls:
            status = "unknown"
        elif any(call["status"] == "in_flight" for call in calls):
            status = "in_flight"
        else:
            status = "answered"
        body = {"query": query, "status": status, "calls": calls}
        return jsonrpc.tool_result(message.get("id"), json.dumps(body, sort_keys=True))
