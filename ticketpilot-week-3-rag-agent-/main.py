from dotenv import load_dotenv
from groq import Groq
import json
import sys

load_dotenv()
client = Groq()
MODEL = "openai/gpt-oss-20b"

ORDERS = {
    "A123": {"status": "Shipped", "eta": "2026-12-10"},
    "A124": {"status": "Processing", "eta": "2026-12-14"},
    "B200": {"status": "Delivered", "eta": "2026-12-01"},
    "B201": {"status": "Cancelled", "eta": None},
    "C300": {"status": "Out for delivery", "eta": "2026-12-08"},
    "C301": {"status": "Delayed", "eta": "2026-12-18"},
}


def lookup_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.upper())
    if order is None:
        return {"error": f"Order {order_id} not found"}
    return {"order_id": order_id.upper(), **order}


tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the status of a customer order by its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, for example A123",
                    }
                },
                "required": ["order_id"],
            },
        },
    }
]

# Optional: pass an order ID on the command line, e.g. python main.py Z999
order_id = sys.argv[1] if len(sys.argv) > 1 else "A123"
messages = [{"role": "user", "content": f"What's the status of order {order_id}?"}]

# Step 1: first request
response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=tools,
    tool_choice="auto",
)
msg = response.choices[0].message

if msg.tool_calls:
    # Step 2: show the tool call
    for call in msg.tool_calls:
        print("Tool name:", call.function.name)
        print("Arguments:", call.function.arguments)
        print("Call ID:", call.id)

    # Step 3: append the assistant's tool-call message
    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.function.name,
                    "arguments": c.function.arguments,
                },
            }
            for c in msg.tool_calls
        ],
    })

    # Step 4: run the tool and send the result back
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        if call.function.name == "lookup_order_status":
            result = lookup_order_status(**args)
        else:
            result = {"error": "Unknown tool"}
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result),
        })

    # Step 5: second request for the final answer
    final = client.chat.completions.create(
        model=MODEL, messages=messages, tools=tools
    )
    print("\nFINAL ANSWER:", final.choices[0].message.content)
else:
    print("No tool call:", msg.content)
