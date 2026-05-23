# tests/test_app_logic.py

from app.tools import get_hotel_recommendations, generate_itinerary, get_flight_options
from app.planner import build_trip_plan


def test_valid_destination_search():
    flights = get_flight_options.invoke({"source": "Hyderabad", "destination": "Goa", "budget": 20000})
    assert isinstance(flights, list)
    assert len(flights) >= 1
    assert "Goa" in flights[0]["route"]

def test_empty_budget_handling():
    # The UI blocks budget<=0; here we validate planner behavior is still safe
    plan = build_trip_plan(destination="Goa", budget=1, interests="Beaches, Food", source="Hyderabad", days=3)
    assert plan["budget"]["input_budget"] == 1
    assert plan["budget"]["breakdown"]["total_estimated"] >= 0

def test_itinerary_generation_accuracy():
    it = generate_itinerary.invoke({"days": 3, "interests": "Beaches, Food, Nightlife"})
    itinerary = it["itinerary"]
    assert "Day 1" in itinerary and "Day 2" in itinerary and "Day 3" in itinerary
    # Should reflect interests
    flat = " ".join(sum(itinerary.values(), []))
    assert "beach" in flat.lower() or "beaches" in flat.lower()
    assert "lunch" in flat.lower() or "seafood" in flat.lower()
    assert "night" in flat.lower() or "casino" in flat.lower() or "club" in flat.lower()

def test_hotel_recommendation_filtering():
    budget_hotels = get_hotel_recommendations.invoke({"location": "Goa", "price_range": "budget"})
    assert all(h["type"] == "budget" for h in budget_hotels)

    premium_hotels = get_hotel_recommendations.invoke({"location": "Goa", "price_range": "premium"})
    assert all(h["type"] == "premium" for h in premium_hotels)