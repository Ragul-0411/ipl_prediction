"""
End-to-End HTTP & Integration Verification for IPL Predict AI Platform.
Tests all endpoints over real HTTP, verifies HTML and asset loading, and checks predictions.
"""

import requests
import json

BASE_URL = "http://127.0.0.1:8888"

def test_e2e():
    print(f"[*] Testing connection to {BASE_URL}...")
    
    # 1. Test index.html
    r = requests.get(f"{BASE_URL}/")
    assert r.status_code == 200, f"Failed to get index.html: {r.status_code}"
    assert "IPL PREDICT AI" in r.text
    assert "Live In-Play Predictor" in r.text
    print("[+] GET / -> 200 OK (HTML loaded correctly)")

    # 2. Test CSS and JS static files
    css_r = requests.get(f"{BASE_URL}/static/css/style.css")
    assert css_r.status_code == 200, "CSS failed to load"
    print("[+] GET /static/css/style.css -> 200 OK")

    js_r = requests.get(f"{BASE_URL}/static/js/app.js")
    assert js_r.status_code == 200, "JS failed to load"
    print("[+] GET /static/js/app.js -> 200 OK")

    # 3. Test Health Endpoint
    h_r = requests.get(f"{BASE_URL}/api/health")
    assert h_r.status_code == 200
    h_data = h_r.json()
    assert h_data["status"] == "online"
    print(f"[+] GET /api/health -> 200 OK | Teams: {h_data['teams_count']}, Venues: {h_data['venues_count']}, Players: {h_data['players_count']}")

    # 4. Test Live In-Play Prediction
    live_payload = {
        "batting_team": "Chennai Super Kings",
        "bowling_team": "Mumbai Indians",
        "venue": "Wankhede Stadium, Mumbai",
        "innings": 1,
        "overs": 10.0,
        "current_score": 85,
        "wickets": 2,
        "runs_last_5": 42,
        "wickets_last_5": 1
    }
    live_r = requests.post(f"{BASE_URL}/api/predict/live", json=live_payload)
    assert live_r.status_code == 200
    live_res = live_r.json()
    assert live_res["success"] is True
    score_p = live_res["score_prediction"]["projected_score"]
    win_p = live_res["win_probability"]["batting_team_win_pct"]
    print(f"[+] POST /api/predict/live -> 200 OK | Projected Score: {score_p}, CSK Win Prob: {win_p}%")

    # 5. Test Pre-Match Prediction
    pre_payload = {
        "team_1": "Chennai Super Kings",
        "team_2": "Mumbai Indians",
        "venue": "Wankhede Stadium, Mumbai",
        "toss_winner": "Chennai Super Kings",
        "toss_decision": "Bowl"
    }
    pre_r = requests.post(f"{BASE_URL}/api/predict/pre-match", json=pre_payload)
    assert pre_r.status_code == 200
    pre_res = pre_r.json()
    assert pre_res["success"] is True
    print(f"[+] POST /api/predict/pre-match -> 200 OK | Favorite: {pre_res['favorite']}")

    # 6. Test Player Performance Prediction
    player_payload = {
        "player_name": "Virat Kohli",
        "opposition_team": "Mumbai Indians",
        "venue": "M Chinnaswamy Stadium, Bengaluru"
    }
    p_r = requests.post(f"{BASE_URL}/api/predict/player", json=player_payload)
    assert p_r.status_code == 200
    p_res = p_r.json()
    assert p_res["success"] is True
    p_data = p_res["data"]
    print(f"[+] POST /api/predict/player -> 200 OK | Virat Kohli Proj Runs: {p_data['projected_runs']}, SR: {p_data['projected_strike_rate']}, Fantasy: {p_data['fantasy_points_predicted']} pts")

    # 7. Test Batter vs Bowler Head-to-Head
    h2h_payload = {
        "batter_name": "Virat Kohli",
        "bowler_name": "Jasprit Bumrah"
    }
    h2h_r = requests.post(f"{BASE_URL}/api/predict/h2h", json=h2h_payload)
    assert h2h_r.status_code == 200
    h2h_res = h2h_r.json()
    assert h2h_res["success"] is True
    h2h_data = h2h_res["data"]
    print(f"[+] POST /api/predict/h2h -> 200 OK | Balls: {h2h_data['balls_faced']}, Runs: {h2h_data['runs_scored']}, SR: {h2h_data['strike_rate']}")

    # 8. Test Monte Carlo Simulation
    sim_payload = {
        "team_1": "Royal Challengers Bengaluru",
        "team_2": "Kolkata Knight Riders",
        "venue": "Eden Gardens, Kolkata",
        "toss_winner": "Kolkata Knight Riders",
        "toss_decision": "Bowl",
        "num_simulations": 1000
    }
    sim_r = requests.post(f"{BASE_URL}/api/simulate/match", json=sim_payload)
    assert sim_r.status_code == 200
    sim_res = sim_r.json()
    assert sim_res["success"] is True
    sim_data = sim_res["data"]
    print(f"[+] POST /api/simulate/match -> 200 OK | 1000 Simulations Complete | Winner: {sim_data['detailed_match_sample']['margin']}")

    print("\n" + "=" * 60)
    print(" [ALL E2E INTEGRATION & API TESTS PASSED SUCCESSFULLY!]")
    print("=" * 60)

if __name__ == "__main__":
    test_e2e()
