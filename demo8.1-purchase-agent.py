"""
Demo 8 – Resumable AI Procurement Agent (LangGraph Persistence + Interrupt)

Scenario: An AI agent handles purchase requests. When a purchase exceeds
€10,000 it must pause for manager approval — which may come hours or days later.

The graph:

  START → lookup_vendors → fetch_pricing → compare_quotes
        → request_approval (INTERRUPTS here — process exits!)
        → submit_purchase_order → notify_employee → END

To simulate a real-world "late second invocation" across process restarts,
we use SqliteSaver (file-based checkpoint) and two CLI modes:

  python demo8.1-purchase-agent.py              # First run  — steps 1-3, then suspends
  python demo8.1-purchase-agent.py --resume     # Second run — manager approves, steps 5-6

Between the two runs the Python process exits completely.  The full agent
state (vendor data, pricing, chosen quote) survives on disk in SQLite.
"""

import sys
import os
import sqlite3
import time
import requests
import operator
from datetime import datetime, timedelta
from typing import Annotated, TypedDict, List
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command, Send
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool

# ─── Data Models & State ──────────────────────────────────────────────────────

class Quote(TypedDict):
    category: str
    product_name: str
    vendor: str
    unit_price: float
    quantity: int
    total: float
    delivery_days: int
    delivery_date: str

class ProcurementState(TypedDict):
    request: str
    parsed_items: list[dict] 
    # operator.add is crucial here! It ensures parallel node returns append to the same list.
    quotes: Annotated[list[Quote], operator.add]
    grand_total: float
    approval_status: str
    po_number: str
    notification: str

class ItemRequirement(BaseModel):
    category: str = Field(description="Product category, e.g., 'laptops' or 'smartphones'")
    quantity: int = Field(description="Total quantity required")

class RequestAnalysis(BaseModel):
    """Information to extract from the user's procurement request."""
    items: List[ItemRequirement]

# State for the dynamically spawned parallel node
class FetchPricingState(TypedDict):
    item: dict

# ─── LLM Setup ────────────────────────────────────────────────────────────────

# Note: Using gemini-2.5-flash as it excels at structured outputs and tool calling.
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# ─── Tools ────────────────────────────────────────────────────────────────────

@tool
def search_market_prices(category: str) -> list[dict]:
    """
    Fetches real-time product data from the external market API.
    Args: category: The product category to search for (e.g., 'laptops', 'smartphones').
    """
    url = f"https://dummyjson.com/products/category/{category}"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json().get("products", [])
    except Exception as e:
        print(f"      [Warning] Market API call failed for {category}: {e}")
        return []

# ─── Node Functions ───────────────────────────────────────────────────────────

def parse_request(state: ProcurementState) -> dict:
    """Step 1 (Task 1 & Bonus): Parse request into multiple quantities/categories."""
    print("\n[Step 1] Analyzing request and extracting items...")
    
    analyzer = llm.with_structured_output(RequestAnalysis)
    prompt = (
        f"Extract the required items and quantities from: '{state['request']}'. "
        f"If onboarding multiple people who each need items, multiply to get the total quantity per item."
    )
    analysis = analyzer.invoke(prompt)
    
    items = [{"category": item.category.lower(), "quantity": item.quantity} for item in analysis.items]
    for item in items:
        print(f"   Parsed requirement: {item['quantity']}x {item['category']}")
    
    return {"parsed_items": items}


def route_to_pricing(state: ProcurementState):
    """Router (Bonus): Fan-out to fetch pricing for EACH parsed item in parallel."""
    # The Send API creates a parallel branch for each item in the parsed_items list
    return [Send("fetch_pricing", {"item": item}) for item in state["parsed_items"]]


def fetch_pricing(state: FetchPricingState) -> dict:
    """Step 2 (Task 4): Scan market for a specific category (runs in parallel)."""
    category = state["item"]["category"]
    qty = state["item"]["quantity"]
    today = datetime.now()
    print(f"\n[Step 2] Scanning market for {qty}x {category}(s)...")

    # 1. Fetch raw products using the tool
    raw_products = search_market_prices.invoke({"category": category})

    # 2. Filtering: Only items available within ~2 weeks (Using your logic)
    valid_products = []
    for p in raw_products:
        ship_info = p.get("shippingInformation", "").lower()
        if "month" in ship_info or "3 weeks" in ship_info or "4 weeks" in ship_info:
            continue
        valid_products.append(p)

    # 3. Fallback & Selection
    if not valid_products:
        print(f"   Warning: No {category} met criteria! Falling back to defaults.")
        best_product = {
            "title": f"Standard Business {category.title()}",
            "brand": "Generic Supplier",
            "price": 499.0 if category == "laptops" else 299.0,
        }
    else:
        # Sort cheapest first and pick the best one
        valid_products.sort(key=lambda x: x["price"])
        best_product = valid_products[0]

    # Calculate final quote data
    unit_price = float(best_product["price"])
    total = unit_price * qty
    
    quote = {
        "category": category,
        "product_name": best_product.get("title", "Unknown"),
        "vendor": best_product.get("brand", "Unknown Vendor"),
        "unit_price": unit_price,
        "quantity": qty,
        "total": total,
        "delivery_days": 7, 
        "delivery_date": (today + timedelta(days=7)).strftime("%b %d, %Y")
    }

    print(f"   ✓ Best {category} quote: {quote['product_name']} from {quote['vendor']} @ €{quote['unit_price']}/ea.")
    
    # Reducer appends this single quote dict into the main state's list of quotes
    return {"quotes": [quote]}


def aggregate_quotes(state: ProcurementState) -> dict:
    """Step 3 (Bonus): Sum the parallel quote results to a grand total."""
    print("\n[Step 3] Aggregating final multi-item order...")
    grand_total = sum(q["total"] for q in state["quotes"])
    print(f"   Grand Total: €{grand_total:,}")
    return {"grand_total": grand_total, "approval_status": "Auto-approved (< €10k)"}


def route_approval(state: ProcurementState):
    """Router (Task 2): Decide whether to request approval or go straight to purchase."""
    if state["grand_total"] > 10000:
        return "require_approval"
    print("\n[Routing] Order <= €10,000. Skipping manager approval.")
    return "skip_approval"


def request_approval(state: ProcurementState) -> dict:
    """Step 4 (Task 2): Human-in-the-loop — request manager approval."""
    print("\n[Step 4] Order exceeds €10,000 — manager approval required!")
    grand_total = state["grand_total"]

    print(f"   ┌──────────────────────────────────────────────┐")
    print(f"   │  APPROVAL NEEDED                             │")
    print(f"   │  Total Amount: €{grand_total:<28,} │")
    for q in state["quotes"]:
        print(f"   │  - {q['quantity']}x {q['product_name'][:18]:<18} (Sub: €{q['total']:<8,}) │")
    print(f"   └──────────────────────────────────────────────┘")

    decision = interrupt({
        "message": f"Approve multi-item purchase order for €{grand_total:,}?",
        "grand_total": grand_total,
        "items": state["quotes"]
    })

    print(f"\n[Step 4] Manager responded: {decision}")
    return {"approval_status": decision}


def route_post_approval(state: ProcurementState):
    """Router (Task 3): Handle Rejections gracefully."""
    status = state.get("approval_status", "").lower()
    if "reject" in status:
        print("\n[Routing] Manager rejected. Skipping PO submission.")
        return "rejected"
    return "approved"


def submit_purchase_order(state: ProcurementState) -> dict:
    """Step 5: Submit the purchase order to the ERP system."""
    print("\n[Step 5] Submitting purchase order to ERP system...")
    time.sleep(1)
    po_number = f"PO-2026-{int(time.time()) % 100000}"
    print(f"   Purchase order created: {po_number}")
    return {"po_number": po_number}


def notify_employee(state: ProcurementState) -> dict:
    """Step 6: Use LLM to draft context-aware notification."""
    print("\n[Step 6] Notifying employee...")
    status = state.get("approval_status", "")
    is_rejected = "reject" in status.lower()

    if is_rejected:
        prompt = f"Write a 1-sentence email to an employee stating their hardware request was REJECTED because: '{status}'."
    else:
        items_str = ", ".join([f"{q['quantity']}x {q['product_name']}" for q in state['quotes']])
        prompt = f"Write a 1-sentence email stating their request for {items_str} was APPROVED. Total: €{state['grand_total']:,}. PO: {state.get('po_number', 'N/A')}."

    response = llm.invoke(prompt)
    print(f"   Notification:\n   \"{response.content.strip()}\"")
    return {"notification": response.content}


# ─── Build the graph ─────────────────────────────────────────────────────────

builder = StateGraph(ProcurementState)

builder.add_node("parse_request", parse_request)
builder.add_node("fetch_pricing", fetch_pricing)
builder.add_node("aggregate_quotes", aggregate_quotes)
builder.add_node("request_approval", request_approval)
builder.add_node("submit_purchase_order", submit_purchase_order)
builder.add_node("notify_employee", notify_employee)

builder.add_edge(START, "parse_request")

# FAN-OUT: parse_request routes to N parallel fetch_pricing nodes
builder.add_conditional_edges("parse_request", route_to_pricing, ["fetch_pricing"])

# FAN-IN: merge parallel executions back to aggregate_quotes
builder.add_edge("fetch_pricing", "aggregate_quotes")

# Task 2: Conditional approval check
builder.add_conditional_edges(
    "aggregate_quotes", route_approval,
    {"require_approval": "request_approval", "skip_approval": "submit_purchase_order"}
)

# Task 3: Rejection routing
builder.add_conditional_edges(
    "request_approval", route_post_approval,
    {"approved": "submit_purchase_order", "rejected": "notify_employee"}
)

builder.add_edge("submit_purchase_order", "notify_employee")
builder.add_edge("notify_employee", END)


# ─── Checkpointer & Main ──────────────────────────────────────────────────────

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "procurement_checkpoints.db")
THREAD_ID = "procurement-thread-final-1"
config = {"configurable": {"thread_id": THREAD_ID}}


def run_first_invocation(graph):
    print("=" * 60)
    print("  FIRST INVOCATION — Employee submits multi-item request")
    print("=" * 60)
    
    # BONUS TASK PROMPT
    request_str = "Onboard 15 new engineers — each needs a laptop and a smartphone."
    print(f"\nEmployee request: \"{request_str}\"")

    result = graph.invoke({"request": request_str}, config)

    # After interrupt, the graph returns
    print("\n" + "=" * 60)
    print("AGENT SUSPENDED — waiting for manager approval")
    print("=" * 60)
    print("\n  To resume and APPROVE, run:")
    print(f"    python {os.path.basename(__file__)} --resume")
    print("  To resume and REJECT, run:")
    print(f"    python {os.path.basename(__file__)} --resume \"Rejected — we only have budget for 5 people right now\"\n")


def run_second_invocation(graph, resume_message: str):
    print("=" * 60)
    print("  SECOND INVOCATION — Manager Responds")
    print("=" * 60)

    saved_state = graph.get_state(config)
    if not saved_state or not saved_state.values:
        print("\nNo saved state found! Run without --resume first.")
        return

    print("\nLoading state from checkpoint...")
    print(f"  ✓ Request: {saved_state.values.get('request', 'N/A')}")
    print(f"  ✓ Grand Total: €{saved_state.values.get('grand_total', 0):,}")
    print(f"  ✓ Resume Action: {resume_message}\n")

    time.sleep(1)
    
    result = graph.invoke(Command(resume=resume_message), config)

    print("\n" + "=" * 60)
    print("PROCUREMENT COMPLETE")
    print("=" * 60)
    print(f"\n  PO Number:    {result.get('po_number', 'N/A')}")
    print(f"  Total:        €{result.get('grand_total', 0):,}")
    print(f"  Final Status: {result.get('approval_status', 'N/A')}\n")


if __name__ == "__main__":
    resume_mode = "--resume" in sys.argv

    if not resume_mode and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"(Cleaned up old checkpoint DB)")

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    try:
        if resume_mode:
            # Check if a custom rejection string was passed via CLI
            custom_msg = "Approved — go ahead with the purchase."
            if len(sys.argv) > 2:
                custom_msg = sys.argv[2]
            run_second_invocation(graph, custom_msg)
        else:
            run_first_invocation(graph)
    finally:
        conn.close()