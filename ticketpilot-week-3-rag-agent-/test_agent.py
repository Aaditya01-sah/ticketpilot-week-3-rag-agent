"""Offline tests (no API key needed). Run: python test_agent.py"""
import json
import logging
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import rag
from agent import load_tickets, parse_final, triage_ticket
from tools import (check_refund_eligibility, classify_ticket_category, is_damaged_or_wrong,
                   lookup_order_status, run_tool)

# Acceptable categories per ticket, from manual review of tickets.json
EXPECTED = {1: {"shipping"}, 2: {"billing"}, 3: {"shipping"}, 4: {"bug"}, 5: {"billing"}, 6: {"shipping"},
            7: {"shipping"}, 8: {"shipping"}, 9: {"shipping"}, 10: {"billing"}, 11: {"shipping"},
            12: {"billing"}, 13: {"bug", "other"}, 14: {"billing"}, 15: {"other"}, 16: {"other"}, 17: {"other"}}


def reply(content=None, calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])


def call(id_, name, args):
    return NS(id=id_, function=NS(name=name, arguments=json.dumps(args)))


class FakeClient:
    """Returns scripted model responses in order and records every request it receives."""
    def __init__(self, script):
        self.script = list(script)
        self.seen = []

        def create(**kw):
            self.seen.append(kw)
            return self.script.pop(0)
        self.chat = NS(completions=NS(create=create))


# ----------------------------------------------------------------- Week 2 tests
def test_tools():
    assert lookup_order_status("a123")["status"] == "Shipped"
    assert "error" in lookup_order_status("Z999")
    assert check_refund_eligibility("B200")["eligible"] is True
    assert check_refund_eligibility("D400")["eligible"] is False      # outside 30 days
    assert check_refund_eligibility("A124")["eligible"] is False      # not delivered
    assert "error" in check_refund_eligibility("Z999")
    assert "error" in run_tool("nope", {}) and "error" in run_tool("lookup_order_status", {"x": 1})
    print("tools ok")


def test_classifier_on_all_tickets():
    wrong = []
    for t in load_tickets():
        got = classify_ticket_category(t["subject"] + " " + t["body"])["category"]
        if got not in EXPECTED[t["id"]]:
            wrong.append((t["id"], got, sorted(EXPECTED[t["id"]])))
    assert not wrong, f"misclassified: {wrong}"
    print("classifier ok (17/17)")


def test_multi_round_loop():
    ticket = load_tickets()[1]  # refund ticket
    client = FakeClient([
        reply(calls=[call("c1", "classify_ticket_category", {"text": "refund"}),
                     call("c2", "lookup_order_status", {"order_id": "B200"})]),
        reply(calls=[call("c3", "check_refund_eligibility", {"order_id": "B200"})]),
        reply("CATEGORY: billing\nREPLY: Hi Priya, your order is eligible for a refund. Thanks!"),
    ])
    out = triage_ticket(ticket, client=client)
    assert out["tools_called"] == ["classify_ticket_category", "lookup_order_status", "check_refund_eligibility"]
    assert out["category"] == "billing" and out["reply"].startswith("Hi Priya") and not out["hit_cap"]
    assert out["sources"] == [] and not out["searched_policy"]
    print("multi-round loop ok")


def test_round_cap():
    looping = [reply(calls=[call(f"c{i}", "lookup_order_status", {"order_id": "A123"})]) for i in range(5)]
    client = FakeClient(looping + [reply("CATEGORY: shipping\nREPLY: Forced final reply.")])
    logger = logging.getLogger("triage")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    out = triage_ticket(load_tickets()[0], client=client)
    logger.removeHandler(handler)
    assert out["hit_cap"] and len(out["tools_called"]) == 5 and out["reply"] == "Forced final reply."
    assert any(r.levelno == logging.WARNING and "cap" in r.getMessage() for r in records)
    print("round cap + warning ok")


def test_guard_blocks_refund_for_damaged_items():
    tickets = {t["id"]: t for t in load_tickets()}
    for tid in (3, 9):
        assert is_damaged_or_wrong(tickets[tid]["subject"] + " " + tickets[tid]["body"])
    for tid in (2, 5, 12, 14):
        assert not is_damaged_or_wrong(tickets[tid]["subject"] + " " + tickets[tid]["body"])
    client = FakeClient([
        reply(calls=[call("c1", "lookup_order_status", {"order_id": "B201"}),
                     call("c2", "check_refund_eligibility", {"order_id": "B201"})]),
        reply("CATEGORY: shipping\nREPLY: A team member will review this."),
    ])
    out = triage_ticket(tickets[9], client=client)
    assert out["tools_called"] == ["lookup_order_status", "check_refund_eligibility (blocked)"]
    tool_msgs = [m for m in client.seen[-1]["messages"] if m["role"] == "tool"]
    assert "skipped" in tool_msgs[-1]["content"]
    client2 = FakeClient([reply(calls=[call("c1", "check_refund_eligibility", {"order_id": "B200"})]),
                          reply("CATEGORY: billing\nREPLY: ok")])
    assert triage_ticket(tickets[2], client=client2)["tools_called"] == ["check_refund_eligibility"]
    print("refund guard ok")


# ----------------------------------------------------------------- Week 3 tests (RAG)
def test_chunking():
    for path in sorted(rag.POLICY_DIR.glob("*.txt")):
        chunks = rag.chunk_text(path.read_text(encoding="utf-8"), path.name)
        assert chunks, path.name
        for c in chunks:
            assert rag._words(c["text"]) <= rag.CHUNK_WORDS + 8, (c["id"], rag._words(c["text"]))
            assert c["id"].startswith(path.name + "#")
    long_text = "Title\n\nLong section\n" + " ".join(f"Sentence number {i} is here." for i in range(60))
    pieces = rag.chunk_text(long_text, "x.txt", max_words=50)
    assert len(pieces) > 3 and all(rag._words(p["text"]) <= 60 for p in pieces)
    ids = [c["id"] for c in rag.build_index(cache_path=Path(tempfile.mkdtemp()) / "c.json")[0]]
    assert len(ids) == len(set(ids)) >= 4 * 2
    print(f"chunking ok ({len(ids)} chunks from {len(list(rag.POLICY_DIR.glob('*.txt')))} documents)")


def test_cache_is_used_on_second_run():
    tmp = Path(tempfile.mkdtemp())
    cache = tmp / "cache.json"
    _, first = rag.build_index(cache_path=cache)
    _, second = rag.build_index(cache_path=cache)
    assert first["embedded"] == first["chunks"] and first["cached"] == 0
    assert second["embedded"] == 0 and second["cached"] == first["chunks"]
    # editing one document re-embeds only the changed chunk(s)
    policy_copy = tmp / "policies"
    shutil.copytree(rag.POLICY_DIR, policy_copy)
    f = policy_copy / "account_policy.txt"
    f.write_text(f.read_text(encoding="utf-8").replace("30 minutes", "45 minutes"), encoding="utf-8")
    _, third = rag.build_index(policy_dir=policy_copy, cache_path=cache)
    assert 0 < third["embedded"] < third["chunks"], third
    print(f"cache ok (run 1 embedded {first['embedded']}, run 2 embedded 0, after 1 edit embedded {third['embedded']})")


def test_retrieval_finds_the_right_document():
    cases = {"refund window change of mind return": "refund_policy.txt",
             "who pays return shipping": "refund_policy.txt",
             "pending charge on cancelled order": "cancellation_policy.txt",
             "can I cancel my order": "cancellation_policy.txt",
             "damaged item photo replacement": "damaged_items_policy.txt",
             "order delayed credit": "shipping_policy.txt",
             "package out for delivery not received": "shipping_policy.txt",
             "account locked failed login": "account_policy.txt",
             "angry customer chargeback escalate": "escalation_policy.txt"}
    for query, doc in cases.items():
        hits = rag.search_policy_docs(query)["results"]
        assert hits and hits[0]["id"].startswith(doc), (query, hits[:1])
    assert len(rag.search_policy_docs("refund window", top_k=1)["results"]) == 1
    assert rag.search_policy_docs("refund window", top_k="oops")["results"]       # bad top_k -> default
    # Regression cases for natural customer wording that previously missed the right document.
    assert rag.search_policy_docs("cancellation before shipment")["results"][0]["id"].startswith("cancellation_policy.txt")
    assert rag.search_policy_docs("delivery note left missing package")["results"][0]["id"].startswith("shipping_policy.txt")
    print("retrieval ok")


def test_unknown_policy_returns_nothing():
    for query in ("price match policy", "price matching policy competitor cheaper", "warranty policy",
                  "extended warranty claim process", "does the product come with a warranty", "student discount"):
        res = rag.search_policy_docs(query)
        assert res["results"] == [] and "cannot confirm" in res["note"], (query, res)
    print("no-policy case ok")


def test_agent_cites_retrieved_chunks():
    ticket = load_tickets()[1]
    client = FakeClient([
        reply(calls=[call("c1", "search_policy_docs", {"query": "refund window change of mind"})]),
        reply("CATEGORY: billing\nSOURCES: refund_policy.txt#1, refund_policy.txt#1\nREPLY: Hi Priya, refunds need 30 days."),
    ])
    out = triage_ticket(ticket, client=client)
    assert out["searched_policy"] and out["retrieved"] and out["sources"] == ["refund_policy.txt#1"]
    assert out["unverified_sources"] == [], out
    tool_msg = [m for m in client.seen[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert "refund_policy.txt#1" in tool_msg                     # chunk text really reached the model
    # a citation that was never retrieved gets flagged
    client2 = FakeClient([
        reply(calls=[call("c1", "search_policy_docs", {"query": "refund window change of mind"})]),
        reply("CATEGORY: billing\nSOURCES: shipping_policy.txt#3\nREPLY: Hi."),
    ])
    assert triage_ticket(ticket, client=client2)["unverified_sources"] == ["shipping_policy.txt#3"]
    cat, sources, body = parse_final("CATEGORY: other\nSOURCES: NONE\nREPLY: We cannot confirm that.", "bug")
    assert (cat, sources, body) == ("other", [], "We cannot confirm that.")
    print("citations ok")


def test_agent_says_cannot_confirm_when_no_policy():
    ticket = {t["id"]: t for t in load_tickets()}[16]            # price-match ticket
    client = FakeClient([
        reply(calls=[call("c1", "search_policy_docs", {"query": "price match policy"})]),
        reply("CATEGORY: other\nSOURCES: NONE\nREPLY: I cannot confirm a price match policy; a team member will follow up."),
    ])
    out = triage_ticket(ticket, client=client)
    tool_msg = [m for m in client.seen[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert '"results": []' in tool_msg and "cannot confirm" in tool_msg   # the model was told nothing matched
    assert out["retrieved"] == [] and out["sources"] == [] and out["unverified_sources"] == []
    print("agent no-policy flow ok")


if __name__ == "__main__":
    test_tools(); test_classifier_on_all_tickets(); test_multi_round_loop(); test_round_cap()
    test_guard_blocks_refund_for_damaged_items()
    test_chunking(); test_cache_is_used_on_second_run(); test_retrieval_finds_the_right_document()
    test_unknown_policy_returns_nothing(); test_agent_cites_retrieved_chunks()
    test_agent_says_cannot_confirm_when_no_policy()
    print("ALL TESTS PASSED")
