"""Tools for the triage agent. Every tool returns a plain, JSON-serialisable dict."""
import re
from datetime import date

from rag import search_policy_docs

TODAY = date(2026, 12, 10)  # fixed so results are reproducible
REFUND_WINDOW_DAYS = 30

ORDERS = {
    "A123": {"customer_email": "aaditya@example.com", "item": "Wireless Headphones", "total": 79.99,
             "status": "Shipped", "eta": "2026-12-10", "delivered_on": None},
    "A124": {"customer_email": "aaditya@example.com", "item": "USB-C Cable", "total": 12.50,
             "status": "Processing", "eta": "2026-12-14", "delivered_on": None},
    "B200": {"customer_email": "priya@example.com", "item": "Mechanical Keyboard", "total": 129.00,
             "status": "Delivered", "eta": "2026-12-01", "delivered_on": "2026-12-01"},
    "B201": {"customer_email": "priya@example.com", "item": "Desk Lamp", "total": 34.00,
             "status": "Cancelled", "eta": None, "delivered_on": None},
    "C300": {"customer_email": "sam@example.com", "item": "Backpack", "total": 59.00,
             "status": "Out for delivery", "eta": "2026-12-08", "delivered_on": None},
    "C301": {"customer_email": "sam@example.com", "item": "Water Bottle", "total": 22.00,
             "status": "Delayed", "eta": "2026-12-18", "delivered_on": None},
    "D400": {"customer_email": "sam@example.com", "item": "Monitor Stand", "total": 45.00,
             "status": "Delivered", "eta": "2026-10-15", "delivered_on": "2026-10-15"},
}


def lookup_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"error": f"Order {order_id} not found"}
    return {"order_id": order_id.strip().upper(), **order}


def check_refund_eligibility(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"error": f"Order {order_id} not found"}
    status = order["status"]
    if status == "Cancelled":
        return {"eligible": False, "reason": "Order is already cancelled"}
    if status != "Delivered":
        return {"eligible": False,
                "reason": f"Order not delivered yet (status: {status}). Cancel instead if still Processing."}
    days = (TODAY - date.fromisoformat(order["delivered_on"])).days
    if days <= REFUND_WINDOW_DAYS:
        return {"eligible": True, "days_since_delivery": days, "refund_amount": order["total"]}
    return {"eligible": False, "days_since_delivery": days,
            "reason": f"Outside the {REFUND_WINDOW_DAYS}-day refund window"}


# ---- classify_ticket_category: simple keyword rules ---------------------------------
def _any(patterns, text):
    return any(re.search(p, text) for p in patterns)


def _count(weighted, text):
    return sum(w for p, w in weighted if re.search(p, text))


# Phrases that say something went wrong (used to avoid mislabelling a thank-you note).
_PROBLEM = [r"\bnot\b", r"\bnever\b", r"\bbroken\b", r"\bcracked\b", r"\bdamaged\b", r"\bwrong\b",
            r"\brefund", r"\bcharge", r"\bdelay", r"\blocked\b", r"\berror\b", r"\bcan'?t\b"]
_POSITIVE = [r"\bthanks\b", r"\bthank you\b"]
# Account / software problems.
_BUG = [r"\blog ?in\b", r"\bpassword\b", r"\blocked\b", r"\berror\b", r"\bcrash", r"\bbug\b", r"\bglitch"]
# Item arrived damaged or wrong: a fulfilment issue, even if the customer mentions a refund/charge.
_DAMAGED = [r"\bcracked\b", r"\bbroken\b", r"\bdamaged\b", r"\bdefective\b", r"\bwrong (item|product)\b",
            r"\bright item\b", r"\binstead\b"]
# Weighted scores: money words are strong, order/delivery words are weaker.
_BILLING = [(r"\brefund", 2), (r"\bcharge", 2), (r"\bbill", 2), (r"\binvoice", 2), (r"\bpayment", 2),
            (r"\bmoney", 2), (r"\bcard\b", 1), (r"\breturn", 1), (r"\bsend(ing)? (it |them )?back\b", 1)]
_SHIPPING = [(r"\bship", 1), (r"\bdeliver", 1), (r"\barriv", 1), (r"\btrack", 1), (r"\bpackage\b", 1),
             (r"\bdelay", 1), (r"\bcancel", 1), (r"\border", 1), (r"\bwhere is\b", 1)]


def classify_ticket_category(text: str) -> dict:
    t = text.lower()
    if _any(_POSITIVE, t) and not _any(_PROBLEM, t):
        return {"category": "other"}                      # pure thank-you / feedback
    if _any(_BUG, t):
        return {"category": "bug"}
    if _any(_DAMAGED, t):
        return {"category": "shipping"}
    billing, shipping = _count(_BILLING, t), _count(_SHIPPING, t)
    if billing or shipping:
        return {"category": "billing" if billing > shipping else "shipping"}
    if re.search(r"\bnot working\b", t):                  # vague "it's broken" with no other clue
        return {"category": "bug"}
    return {"category": "other"}


def is_damaged_or_wrong(text: str) -> bool:
    """True if the ticket reports a damaged, defective or wrong item (used by the agent's guard)."""
    return _any(_DAMAGED, text.lower())


REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "search_policy_docs": search_policy_docs,
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "lookup_order_status",
        "description": "Get the status, item, total and dates for an order. Call this whenever the ticket has an order ID.",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. A123"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "classify_ticket_category",
        "description": "Suggest a category (billing, shipping, bug or other) for the ticket using keyword rules. "
                       "Call this once on the ticket's subject and body.",
        "parameters": {"type": "object",
                       "properties": {"text": {"type": "string", "description": "The ticket subject and body"}},
                       "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "check_refund_eligibility",
        "description": "Check whether an order is refundable under the 30-day change-of-mind policy. ONLY call "
                       "this when the customer simply wants to return an item they no longer want. Do NOT call "
                       "it when the item arrived damaged, defective or wrong (those get a replacement or refund "
                       "without this check), and do NOT call it for delivery, account, cancelled-order charge, "
                       "or thank-you tickets.",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. B200"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "search_policy_docs",
        "description": "Search the company policy documents (refunds, shipping, damaged items, cancellations, accounts, "
                       "escalation). Returns the most relevant chunks, each with an id you must cite. Call this BEFORE "
                       "writing any reply that states a refund, deadline, time frame, fee, credit or other policy rule. "
                       "If no chunks come back, no policy covers the question.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string",
                                                "description": "Short, specific search phrase, e.g. 'refund window change of mind'"},
                                      "top_k": {"type": "integer", "description": "How many chunks to return (1-5, default 3)"}},
                       "required": ["query"]}}},
]


def run_tool(name: str, args: dict) -> dict:
    """Safe dispatcher: never raises, so the model always gets a tool result back."""
    func = REGISTRY.get(name)
    if func is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return func(**args)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}
