# planner.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, Any, List

from langsmith import traceable
from app.tools import get_flight_options, get_hotel_recommendations, generate_itinerary


@dataclass
class BudgetBreakdown:
    flights: int
    stay: int
    local_transport: int
    food_activities: int

    @property
    def total(self) -> int:
        return self.flights + self.stay + self.local_transport + self.food_activities


def _pick_price_range(per_night: int) -> str:
    if per_night <= 3000:
        return "budget"
    if per_night <= 5000:
        return "mid"
    return "premium"


@traceable(name="travel_plan_request", tags=["streamlit", "travel-planner-lab"])
def build_trip_plan(
    destination: str,
    budget: int,
    interests: str,
    source: str = "Hyderabad",
    days: int = 3,
) -> Dict[str, Any]:
    """
    Build an end-to-end plan using tools (traced).
    Uses deterministic logic so it works in demo mode too.
    """
    start = time.perf_counter()

    # Budget heuristics (for 2 people)
    # Keep flights <= 50% max, stay <= 40% max, rest for local+food
    flights_budget = int(budget * 0.50)
    stay_budget = int(budget * 0.40)
    local_transport_budget = int(budget * 0.06)
    food_activities_budget = budget - (flights_budget + stay_budget + local_transport_budget)

    # Nights = days - 1 (3-day quick trip = 2 nights)
    nights = max(days - 1, 1)
    per_night_target = max(stay_budget // nights, 1000)
    price_range = _pick_price_range(per_night_target)

    # Tool calls (these will appear as tool runs in LangSmith)
    flights = get_flight_options.invoke({"source": source, "destination": destination, "budget": flights_budget})
    hotels = get_hotel_recommendations.invoke({"location": destination, "price_range": price_range})

    itinerary_start = time.perf_counter()
    itinerary_payload = generate_itinerary.invoke({"destination": destination,"days": days,"interests": interests})
    itinerary_time_s = round(time.perf_counter() - itinerary_start, 4)

    # Pick best hotel (highest rating under per-night target if possible)
    chosen = None
    for h in hotels:
        if h["nightly"] <= per_night_target:
            chosen = h
            break
    chosen = chosen or (hotels[0] if hotels else None)

    stay_cost = (chosen["nightly"] * nights) if chosen else 0
    flight_cost = flights[0]["total_price"] if flights else 0

    breakdown = BudgetBreakdown(
        flights=flight_cost,
        stay=stay_cost,
        local_transport=local_transport_budget,
        food_activities=food_activities_budget,
    )

    latency_s = round(time.perf_counter() - start, 4)

    return {
        "meta": {
            "source": source,
            "destination": destination,
            "days": days,
            "nights": nights,
            "price_range": price_range,
            "latency_s": latency_s,
            "itinerary_generation_time_s": itinerary_time_s,
            "demo_mode": os.getenv("OPENAI_API_KEY", "").startswith("sk-demo"),
        },
        "selected_flight": flights[0] if flights else None,
        "flight_options": flights,
        "selected_hotel": chosen,
        "hotel_options": hotels,
        "itinerary": itinerary_payload.get("itinerary", {}),
        "recommended_activities": itinerary_payload.get("recommended_activities", []),
        "budget": {
            "input_budget": budget,
            "breakdown": {
                "flights": breakdown.flights,
                "stay": breakdown.stay,
                "local_transport": breakdown.local_transport,
                "food_activities": breakdown.food_activities,
                "total_estimated": breakdown.total,
                "buffer_remaining": max(budget - breakdown.total, 0),
            },
        },
    }