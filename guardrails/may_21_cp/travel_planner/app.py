# app.py
from __future__ import annotations

import os
import time
import streamlit as st
from dotenv import load_dotenv

from app.planner import build_trip_plan
from app.monitoring import Metrics, log_event, new_session_id, safe_call

# ---- Load environment ----
load_dotenv()

st.set_page_config(page_title="AI Travel Planner", layout="wide")

# ---- Session state init ----
if "session_id" not in st.session_state:
    st.session_state.session_id = new_session_id()

if "metrics" not in st.session_state:
    st.session_state.metrics = Metrics()

if "history" not in st.session_state:
    st.session_state.history = []

session_id = st.session_state.session_id
metrics: Metrics = st.session_state.metrics

# ---- Sidebar ----
with st.sidebar:
    st.title("🔎 Observability")
    st.write("LangSmith Tracing:", os.getenv("LANGCHAIN_TRACING_V2", "false"))
    st.write("Project:", os.getenv("LANGCHAIN_PROJECT", ""))
    st.write("Demo mode:", os.getenv("OPENAI_API_KEY", "").startswith("sk-demo"))

    st.divider()

    if st.button("🧹 Clear conversation"):
        st.session_state.history = []
        st.rerun()

# ---- Title ----
st.title("🧳 AI Travel Planner")

# ---- Inputs ----
col1, col2, col3, col4 = st.columns(4)

with col1:
    source = st.text_input("Source City", value="Hyderabad")

with col2:
    destination = st.text_input("Destination", value="Goa")

with col3:
    budget = st.number_input("Budget (₹)", min_value=0, value=25000)

with col4:
    days = st.number_input("Days", min_value=1, value=3)

interests = st.text_input(
    "Interests (comma separated)",
    value="Beaches, Food, Nightlife"
)

# ✅ FIX: Define button
generate = st.button("Generate Plan", type="primary")

# ---- Validation & Execution ----
if generate:
    error = None

    if not destination.strip():
        error = "Destination cannot be empty."
    elif budget <= 0:
        error = "Budget must be greater than 0."

    if error:
        st.error(error)
        log_event(
            "validation_error",
            session_id,
            {"destination": destination, "budget": int(budget), "error": error},
        )

    else:
        # ---- Log user query ----
        user_query = f"Plan trip: {source} → {destination}, Budget ₹{budget}, Days {days}, Interests {interests}"
        st.session_state.history.append({"role": "user", "content": user_query})

        log_event("user_query", session_id, {"query": user_query})
        metrics.total_requests += 1

        # ---- Build trip plan ----
        start = time.perf_counter()

        plan = safe_call(
            event_name="build_trip_plan",
            session_id=session_id,
            fn=build_trip_plan,
            metrics=metrics,
            source=source.strip(),
            destination=destination.strip(),
            budget=int(budget),
            interests=interests,
            days=int(days),
        )

        elapsed = round(time.perf_counter() - start, 4)

        # ---- Logging ----
        log_event(
            "itinerary_generation_time",
            session_id,
            {
                "itinerary_generation_time_s": plan["meta"]["itinerary_generation_time_s"],
                "total_latency_s": plan["meta"]["latency_s"],
                "wall_time_s": elapsed,
            },
        )

        st.session_state.history.append(
            {"role": "assistant", "content": "Generated trip plan."}
        )

        log_event(
            "assistant_response",
            session_id,
            {"summary": "Generated trip plan", "latency_s": elapsed},
        )

        # ---- OUTPUTS ----

        # ✅ Itinerary
        st.subheader("✅ Day-wise Itinerary")
        for day, items in plan["itinerary"].items():
            with st.expander(day, expanded=True):
                for item in items:
                    st.write("•", item)

        # ✅ Hotels
        st.subheader("🏨 Hotels")

        selected_hotel = plan.get("selected_hotel")

        if selected_hotel:
            st.success(
                f"{selected_hotel['name']} ({selected_hotel['area']}) "
                f"₹{selected_hotel['nightly']} | ⭐ {selected_hotel['rating']}"
            )

        for hotel in plan.get("hotel_options", []):
            st.write(
                f"- {hotel['name']} ({hotel['area']}) ₹{hotel['nightly']} ⭐ {hotel['rating']}"
            )

        # ✅ Flights
        st.subheader("✈️ Flights")

        selected_flight = plan.get("selected_flight")

        if selected_flight:
            st.info(
                f"{selected_flight['airline']} {selected_flight['route']} "
                f"₹{selected_flight['total_price']}"
            )

        for flight in plan.get("flight_options", []):
            st.write(
                f"- {flight['airline']} {flight['route']} ₹{flight['total_price']}"
            )

        # ✅ Activities
        st.subheader("🎯 Activities")
        for activity in plan.get("recommended_activities", []):
            st.write("•", activity)

        # ✅ Budget
        st.subheader("💰 Budget Summary")

        b = plan["budget"]["breakdown"]

        st.write(f"Flights: ₹{b['flights']}")
        st.write(f"Stay: ₹{b['stay']}")
        st.write(f"Transport: ₹{b['local_transport']}")
        st.write(f"Food & Activities: ₹{b['food_activities']}")

        st.write(f"**Total: ₹{b['total_estimated']} / ₹{plan['budget']['input_budget']}**")
        st.write(f"Remaining: ₹{b['buffer_remaining']}")

        st.caption(
            f"Session: {session_id} | Requests: {metrics.total_requests} | Failed Calls: {metrics.failed_api_calls}"
        )

# ---- Conversation Flow ----
with st.expander("🧾 Conversation History"):
    for msg in st.session_state.history:
        st.write(f"**{msg['role']}**: {msg['content']}")