"""TicketPilot: support-ticket triage agent. Multi-round tool loop + RAG over company policies."""
import json
import logging
import re
import sys
import time

from dotenv import load_dotenv

from tools import TOOL_SCHEMAS, is_damaged_or_wrong, run_tool

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stdout)
log = logging.getLogger("triage")

MODEL = "openai/gpt-oss-20b"
MAX_ROUNDS = 5  # safety cap on tool-call rounds

SYSTEM_PROMPT = """You are a customer-support triage agent. For each ticket you must:
1. Gather the context you need using tools, then
2. Draft a short, polite reply that is grounded in company policy, and
3. Suggest a category: billing, shipping, bug, or other.

Tool rules:
- Always call classify_ticket_category once, with the ticket's subject and body.
- If the ticket reports a problem or asks about an order and has an order ID, call lookup_order_status.
  Do NOT call it for thank-you or feedback notes.
- Call search_policy_docs BEFORE drafting any reply that mentions a refund, return, deadline, delivery time,
  credit, cancellation, account lockout or any other policy rule, and also when the customer asks whether a
  policy exists. Use a short, specific query such as "refund window change of mind". You may search more than
  once with different queries. Do not search for pure thank-you notes.
- Call check_refund_eligibility ONLY when the customer wants to return an item they simply don't want.
  Never call it for damaged or wrong items, delivery questions, account problems, charges on a cancelled
  order, or thank-you notes.
- Call independent tools together in the same step. Do not call tools you don't need.

Category rules:
- billing: refunds, returns, charges, payments.
- shipping: where an order is, delays, cancellations, and items that arrived damaged or wrong.
- bug: login, password, account lockouts, and site/app errors.
- other: policy questions, thank-you notes, or anything unclear.
The classify tool is only a keyword suggestion; you may override it if the ticket clearly belongs elsewhere.

Grounding rules (very important):
- Every policy claim (a deadline, time frame, amount, fee, who pays, or what we will or won't do) must come from a
  chunk returned by search_policy_docs or from another tool result. Never state a policy from your own knowledge.
- If search_policy_docs returns no chunks, or the chunks do not answer the question, say plainly that you cannot
  confirm that policy and that a team member will follow up. Do not guess, and do not promise anything.
- If a retrieved policy is less generous than the customer expects, state it politely and accurately.
- Do not promise actions (unlocking accounts, contacting carriers, shipping replacements, sending labels or
  emails) unless a retrieved policy says we do them.
- If tool data conflicts with the ticket, do not decide who is right. Example: the order shows Cancelled but the
  customer says an item arrived. Say our system does not match what they received and a team member will review
  it. Only do this when the customer reports a problem, never for thank-you notes.
- If a tool says an order was not found, say so honestly and ask the customer to double-check the number.
- Never infer a policy threshold from an incomplete date. In particular, offer the 10% delayed-order credit
  ONLY when tool data establishes that the order is at least 7 days past its estimated delivery date. A future
  ETA or a missing original estimated date is not proof that the threshold has been met.
- For password resets, repeat only the steps stated in account_policy.txt. Do not offer to resend a reset link
  or unlock an account unless a policy chunk explicitly authorizes that action.
- For a missing package, do not invent a reason for the carrier's behaviour. Follow the retrieved package-not-
  received policy steps exactly; if no relevant chunk is retrieved, say you cannot confirm the process.
- Do not make claims about membership benefits unless a retrieved policy chunk covers that membership.
- For a cancelled order, distinguish the policy's refund process from proof that a payment has already been
  processed. Do not say a refund has been completed unless a tool confirms the transaction.
- If the ticket is too vague, ask one clarifying question.
- Never use placeholders like [Your Name]. Sign off as "Customer Support Team". Write plain text.

When you have what you need, STOP calling tools and finish with EXACTLY this format:
CATEGORY: <billing|shipping|bug|other>
SOURCES: <the policy chunk ids you relied on, exactly as returned (e.g. refund_policy.txt#1), comma-separated, or NONE>
REPLY: <email under 100 words, starting with a greeting and ending with a sign-off>"""


def format_ticket(t: dict) -> str:
    return (f"Ticket #{t['id']}\nSubject: {t['subject']}\nFrom: {t['customer_email']}\n"
            f"Order ID: {t['order_id'] or 'none provided'}\n\n{t['body']}")


def parse_final(text: str, fallback: str) -> tuple:
    """Split the model's final message into (category, cited chunk ids, reply)."""
    text = text or ""
    cat = re.search(r"CATEGORY:\s*(billing|shipping|bug|other)", text, re.I)
    src = re.search(r"SOURCES:\s*(.*)", text, re.I)
    reply = re.search(r"REPLY:\s*(.*)", text, re.S | re.I)
    category = cat.group(1).lower() if cat else fallback
    sources = list(dict.fromkeys(re.findall(r"[\w\-]+\.txt#\d+", src.group(1)))) if src else []
    body = reply.group(1).strip() if reply else text.strip()
    return category, sources, body.replace("\\n", "\n")  # turn literal \n into real line breaks


def triage_ticket(ticket: dict, client=None, max_rounds: int = MAX_ROUNDS) -> dict:
    if client is None:
        from groq import Groq
        client = Groq(max_retries=8)

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_ticket(ticket)}]
    tools_called, retrieved, suggested, hit_cap = [], [], "other", False
    ticket_text = f"{ticket['subject']} {ticket['body']}"

    def finish(msg):
        category, sources, reply = parse_final(msg.content, suggested)
        return {"id": ticket["id"], "subject": ticket["subject"], "category": category,
                "tools_called": tools_called, "reply": reply, "hit_cap": hit_cap,
                "sources": sources, "retrieved": retrieved,
                "unverified_sources": [s for s in sources if s not in retrieved],  # cited but never retrieved
                "searched_policy": "search_policy_docs" in tools_called}

    for round_no in range(1, max_rounds + 1):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SCHEMAS, tool_choice="auto")
        msg = resp.choices[0].message
        if not msg.tool_calls:                      # final, non-tool-call message -> done
            return finish(msg)

        messages.append({"role": "assistant", "content": None,
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name,
                                                      "arguments": c.function.arguments}}
                                        for c in msg.tool_calls]})
        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if call.function.name == "check_refund_eligibility" and is_damaged_or_wrong(ticket_text):
                # Guard: the 30-day change-of-mind check doesn't apply to damaged/wrong items.
                result = {"skipped": True,
                          "reason": "The customer reports a damaged or wrong item, so the 30-day refund check "
                                    "does not apply. Search the policy documents for how damaged or wrong items "
                                    "are handled. If the order status is not Delivered, tell the customer our "
                                    "system does not match what they received and a team member will review it."}
                tools_called.append("check_refund_eligibility (blocked)")
                log.warning("ticket %s: blocked check_refund_eligibility (damaged/wrong item)", ticket["id"])
            else:
                result = run_tool(call.function.name, args)
                tools_called.append(call.function.name)
            if call.function.name == "classify_ticket_category" and "category" in result:
                suggested = result["category"]
            if call.function.name == "search_policy_docs":
                for hit in result.get("results", []):
                    if hit["id"] not in retrieved:
                        retrieved.append(hit["id"])
            log.info("ticket %s round %d: %s(%s) -> %s",
                     ticket["id"], round_no, call.function.name, args, json.dumps(result))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    # Cap reached: warn, then force a final answer with no more tool calls.
    hit_cap = True
    log.warning("ticket %s hit the %d-round tool-call cap; forcing a final answer", ticket["id"], max_rounds)
    resp = client.chat.completions.create(
        model=MODEL, messages=messages, tools=TOOL_SCHEMAS, tool_choice="none")
    return finish(resp.choices[0].message)


def load_tickets(path: str = "tickets.json") -> list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles can't print some characters otherwise
    tickets = load_tickets()
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        tickets = [t for t in tickets if t["id"] == int(sys.argv[1])]

    from groq import Groq, RateLimitError
    client = Groq(max_retries=8)
    results = []
    for t in tickets:
        try:
            out = triage_ticket(t, client=client)
        except RateLimitError:
            print(f"#{t['id']} skipped: rate limit hit. Re-run it with: python agent.py {t['id']}")
            continue
        results.append(out)
        print("=" * 72)
        print(f"#{out['id']}  {out['subject']}")
        print(f"  category  : {out['category']}")
        print(f"  tools     : {' -> '.join(out['tools_called']) or '(none)'}")
        print(f"  retrieved : {', '.join(out['retrieved']) or 'none'}")
        if out["sources"]:
            flag = "verified" if not out["unverified_sources"] else "UNVERIFIED: " + ", ".join(out["unverified_sources"])
            print(f"  sources   : {', '.join(out['sources'])} ({flag})")
        else:
            print("  sources   : none")
        print(f"  reply     :\n{out['reply']}\n")
        time.sleep(6)  # stay under the tokens-per-minute limit

    print("=" * 72)
    print(f"{'ID':<4}{'CATEGORY':<10}{'POLICY SEARCH':<15}TOOLS")
    for r in results:
        print(f"{r['id']:<4}{r['category']:<10}{'yes' if r['searched_policy'] else 'no':<15}"
              f"{', '.join(r['tools_called'])}{'  [HIT CAP]' if r['hit_cap'] else ''}")


if __name__ == "__main__":
    main()
