# tools.py
from __future__ import annotations
from typing import List, Dict, Any
from langchain_core.tools import tool
from langsmith import traceable


@tool
@traceable(name="get_flight_options")
def get_flight_options(source: str, destination: str, budget: int):
    """
    Returns available flight options between source and destination
    within the given budget for 2 travelers.
    """
    base_price = 5000

    routes = [
        {"airline": "IndiGo", "route": f"{source}-{destination}", "price": base_price + 2000},
        {"airline": "Air India", "route": f"{source}-{destination}", "price": base_price + 3500},
        {"airline": "SpiceJet", "route": f"{source}-{destination}", "price": base_price + 1500},
    ]

    return [r for r in routes if r["price"] <= budget] or routes[:2]

@tool
@traceable(name="get_hotel_recommendations")
def get_hotel_recommendations(location: str, price_range: str):
    """
    Returns hotel recommendations for a given location
    filtered by price range (budget, mid, premium).
    """
    base_prices = {
        "goa": 2500,
        "manali": 2000,
        "mumbai": 4000,
        "delhi": 3500,
        "ooty": 2200,
    }

    location = location.lower()
    base = base_prices.get(location, 3000)

    return [
        {"name": f"{location.title()} Budget Stay", "price": base},
        {"name": f"{location.title()} Comfort Hotel", "price": base + 1500},
        {"name": f"{location.title()} Premium Resort", "price": base + 4000},
    ]

    # Normalize
    pr = (price_range or "").strip().lower()
    if pr not in {"budget", "mid", "premium"}:
        pr = "mid"

    filtered = [h for h in inventory if h["type"] == pr]
    # Sort by rating desc, then price asc
    filtered = sorted(filtered, key=lambda x: (-x["rating"], x["nightly"]))
    return filtered[:4]

@tool
@traceable(name="generate_itinerary")
def generate_itinerary(destination: str, days: int, interests: str):
    """
    Generates a day-wise travel itinerary based on destination type
    (beach, hill station, metro, or general) and user interests.
    """
    destination = destination.lower()

    BEACH = ["goa", "bali", "maldives"]
    HILL = ["manali", "ooty", "shimla"]
    METRO = ["mumbai", "delhi", "bangalore"]

    if destination in BEACH:
        city_type = "beach"
    elif destination in HILL:
        city_type = "hill"
    elif destination in METRO:
        city_type = "metro"
    else:
        city_type = "general"

    interests_set = [i.strip().lower() for i in interests.split(",")]

    itinerary = {}

    for d in range(1, days + 1):
        if city_type == "beach":
            plan = ["Beach visit", "Water sports", "Seafood lunch", "Sunset"]
        elif city_type == "hill":
            plan = ["Sightseeing", "Trekking", "Lake visit", "Relax"]
        elif city_type == "metro":
            plan = ["City tour", "Shopping", "Dining", "Nightlife"]
        else:
            plan = ["Explore city", "Food", "Shopping"]

        itinerary[f"Day {d}"] = plan

    return {"city_type": city_type, "itinerary": itinerary}
