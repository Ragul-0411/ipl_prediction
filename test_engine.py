"""
Automated Test Suite for IPL Prediction Engine.
Tests:
1. Score prediction consistency & bounds
2. Win probability calculation & logic (target chase, 1st innings par)
3. Wicket prediction range
4. Player performance metrics & fantasy points
5. Batter vs Bowler Head-to-Head retrieval
6. Monte Carlo match simulation stability & distribution
7. FastAPI HTTP endpoints
"""

import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.ml.predictors import (
    predict_score,
    predict_win_probability,
    predict_wickets,
    predict_player_performance,
    predict_head_to_head
)
from backend.ml.simulator import run_monte_carlo_simulation


def test_score_prediction_1st_innings():
    res = predict_score(
        batting_team="Chennai Super Kings",
        bowling_team="Mumbai Indians",
        venue="Wankhede Stadium, Mumbai",
        innings=1,
        overs=10.0,
        current_score=85,
        wickets=2,
        runs_last_5=42,
        wickets_last_5=1
    )
    assert 130 <= res["projected_score"] <= 260
    assert res["score_range_min"] <= res["projected_score"] <= res["score_range_max"]
    assert res["phase_breakdown"]["powerplay_overs_1_6"] > 0
    assert res["phase_breakdown"]["middle_overs_7_15"] > 0
    assert res["phase_breakdown"]["death_overs_16_20"] > 0


def test_win_probability_chase_scenario():
    # In a tight chase: 170/2 chasing 180 in 18 overs -> Batting team should have high win prob
    res = predict_win_probability(
        batting_team="Royal Challengers Bengaluru",
        bowling_team="Kolkata Knight Riders",
        venue="M Chinnaswamy Stadium, Bengaluru",
        innings=2,
        overs=18.0,
        current_score=170,
        wickets=2,
        runs_last_5=50,
        wickets_last_5=0,
        target=180
    )
    assert res["batting_team_win_pct"] > 60.0
    assert res["required_run_rate"] is not None
    assert len(res["win_probability_curve"]) > 0


def test_wicket_prediction():
    res = predict_wickets(
        batting_team="Gujarat Titans",
        bowling_team="Rajasthan Royals",
        venue="Narendra Modi Stadium, Ahmedabad",
        innings=1,
        overs=12.0,
        current_score=95,
        wickets=3,
        runs_last_5=35,
        wickets_last_5=1
    )
    assert res["current_wickets"] == 3
    assert 3 <= res["projected_final_wickets"] <= 10
    assert 0 <= res["wicket_probability_next_2_overs_pct"] <= 100


def test_player_performance_prediction():
    res = predict_player_performance(
        player_name="Virat Kohli",
        opposition_team="Mumbai Indians",
        venue="M Chinnaswamy Stadium, Bengaluru"
    )
    assert res["player_name"] == "Virat Kohli"
    assert res["projected_runs"] > 20
    assert res["projected_strike_rate"] > 100
    assert res["fantasy_points_predicted"] > 20
    assert "milestone_probabilities" in res


def test_head_to_head_lookup():
    res = predict_head_to_head("Virat Kohli", "Jasprit Bumrah")
    assert res["batter"] == "Virat Kohli"
    assert res["bowler"] == "Jasprit Bumrah"
    assert res["balls_faced"] > 0
    assert res["runs_scored"] > 0
    assert res["strike_rate"] > 0


def test_monte_carlo_simulator():
    res = run_monte_carlo_simulation(
        team_1="Chennai Super Kings",
        team_2="Mumbai Indians",
        venue="MA Chidambaram Stadium, Chepauk, Chennai",
        toss_winner="Chennai Super Kings",
        toss_decision="Bowl",
        num_simulations=500
    )
    assert res["num_simulations"] == 500
    assert "win_probabilities" in res
    assert "detailed_match_sample" in res
    assert len(res["detailed_match_sample"]["innings_1"]["timeline"]) > 0


def test_fastapi_endpoints():
    client = TestClient(app)
    
    # 1. Health check
    h_res = client.get("/api/health")
    assert h_res.status_code == 200
    assert h_res.json()["status"] == "online"
    
    # 2. Teams data
    t_res = client.get("/api/data/teams")
    assert t_res.status_code == 200
    assert len(t_res.json()) >= 10
    
    # 3. Live prediction endpoint
    live_res = client.post("/api/predict/live", json={
        "batting_team": "Chennai Super Kings",
        "bowling_team": "Mumbai Indians",
        "venue": "Wankhede Stadium, Mumbai",
        "innings": 1,
        "overs": 10.0,
        "current_score": 85,
        "wickets": 2,
        "runs_last_5": 42,
        "wickets_last_5": 1
    })
    assert live_res.status_code == 200
    data = live_res.json()
    assert data["success"] is True
    assert "score_prediction" in data
    assert "win_probability" in data
    assert "wicket_prediction" in data


if __name__ == "__main__":
    pytest.main(["-v", __file__])
