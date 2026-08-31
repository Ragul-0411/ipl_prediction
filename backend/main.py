"""
FastAPI Server for IPL Match Prediction & Analytics Engine.
Serves Machine Learning inference APIs and hosts the Cyber-Stadium Frontend.
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.schemas import (
    LivePredictionRequest,
    PreMatchPredictionRequest,
    PlayerPredictionRequest,
    HeadToHeadRequest,
    SimulationRequest
)
from backend.ml.dataset import (
    TEAMS_DATA,
    VENUES_DATA,
    PLAYERS_DATA,
    HEAD_TO_HEAD_DATA,
    get_all_teams,
    get_all_venues,
    get_all_players
)
from backend.ml.predictors import (
    predict_score,
    predict_win_probability,
    predict_wickets,
    predict_player_performance,
    predict_head_to_head
)
from backend.ml.simulator import run_monte_carlo_simulation

app = FastAPI(
    title="IPL Predict AI Engine",
    description="Machine Learning Powered Score, Wicket, Win Probability & Player Performance Platform for IPL",
    version="1.0.0"
)

# Enable CORS for cross-origin integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "service": "IPL Predict AI Engine",
        "teams_count": len(TEAMS_DATA),
        "venues_count": len(VENUES_DATA),
        "players_count": len(PLAYERS_DATA)
    }


@app.get("/api/data/teams")
def get_teams():
    return TEAMS_DATA


@app.get("/api/data/venues")
def get_venues():
    return VENUES_DATA


@app.get("/api/data/players")
def get_players():
    return PLAYERS_DATA


@app.get("/api/data/h2h-list")
def get_h2h_list():
    pairs = [{"batter": k[0], "bowler": k[1]} for k in HEAD_TO_HEAD_DATA.keys()]
    return pairs


@app.post("/api/predict/live")
def predict_live_match(req: LivePredictionRequest):
    """
    Combined Live In-Play Match Predictor:
    Calculates projected score range, win probability, and wicket forecast in one payload.
    """
    try:
        score_res = predict_score(
            batting_team=req.batting_team,
            bowling_team=req.bowling_team,
            venue=req.venue,
            innings=req.innings,
            overs=req.overs,
            current_score=req.current_score,
            wickets=req.wickets,
            runs_last_5=req.runs_last_5,
            wickets_last_5=req.wickets_last_5,
            pitch_condition=req.pitch_condition
        )
        
        win_res = predict_win_probability(
            batting_team=req.batting_team,
            bowling_team=req.bowling_team,
            venue=req.venue,
            innings=req.innings,
            overs=req.overs,
            current_score=req.current_score,
            wickets=req.wickets,
            runs_last_5=req.runs_last_5,
            wickets_last_5=req.wickets_last_5,
            target=req.target or 0
        )
        
        wicket_res = predict_wickets(
            batting_team=req.batting_team,
            bowling_team=req.bowling_team,
            venue=req.venue,
            innings=req.innings,
            overs=req.overs,
            current_score=req.current_score,
            wickets=req.wickets,
            runs_last_5=req.runs_last_5,
            wickets_last_5=req.wickets_last_5
        )
        
        return {
            "success": True,
            "match_state": {
                "batting_team": req.batting_team,
                "bowling_team": req.bowling_team,
                "venue": req.venue,
                "innings": req.innings,
                "overs": req.overs,
                "score": f"{req.current_score}/{req.wickets}",
                "target": req.target if req.innings == 2 else None
            },
            "score_prediction": score_res,
            "win_probability": win_res,
            "wicket_prediction": wicket_res
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/pre-match")
def predict_pre_match(req: PreMatchPredictionRequest):
    """
    Pre-Match Win Probability, Par Score, and Matchup Insights.
    """
    try:
        venue_info = VENUES_DATA.get(req.venue, list(VENUES_DATA.values())[0])
        team1_info = TEAMS_DATA.get(req.team_1, {})
        team2_info = TEAMS_DATA.get(req.team_2, {})
        
        # Base ratings and ratings differential
        t1_rating = team1_info.get("overall_rating", 88.0)
        t2_rating = team2_info.get("overall_rating", 88.0)
        
        # Toss advantage
        toss_boost = 2.5
        t1_effective = t1_rating + (toss_boost if req.toss_winner == req.team_1 else -toss_boost)
        t2_effective = t2_rating + (toss_boost if req.toss_winner == req.team_2 else -toss_boost)
        
        # Home venue advantage
        if team1_info.get("home_venue") == req.venue:
            t1_effective += 3.0
        elif team2_info.get("home_venue") == req.venue:
            t2_effective += 3.0
            
        diff = (t1_effective - t2_effective) * 0.18
        prob_t1 = round(1.0 / (1.0 + 2.71828 ** (-diff)) * 100, 1)
        prob_t2 = round(100.0 - prob_t1, 1)
        
        par_1st_innings = venue_info.get("avg_1st_innings_score", 180)
        par_2nd_innings = venue_info.get("avg_2nd_innings_score", 170)
        
        return {
            "success": True,
            "team_1": req.team_1,
            "team_2": req.team_2,
            "venue": req.venue,
            "toss_winner": req.toss_winner,
            "toss_decision": req.toss_decision,
            "win_probability": {
                req.team_1: prob_t1,
                req.team_2: prob_t2
            },
            "favorite": req.team_1 if prob_t1 >= prob_t2 else req.team_2,
            "venue_insights": {
                "par_1st_innings_score": par_1st_innings,
                "par_2nd_innings_score": par_2nd_innings,
                "toss_advantage_for_chase_pct": venue_info.get("toss_chase_win_pct", 53.0),
                "pitch_type": venue_info.get("pitch_type", "Balanced"),
                "boundary_size": venue_info.get("boundary_size", "Medium")
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/player")
def predict_player(req: PlayerPredictionRequest):
    """
    Player Performance, Fantasy Impact & Milestone Probabilities.
    """
    try:
        res = predict_player_performance(
            player_name=req.player_name,
            opposition_team=req.opposition_team,
            venue=req.venue,
            pitch_condition=req.pitch_condition or "Normal"
        )
        return {"success": True, "data": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/h2h")
def predict_h2h(req: HeadToHeadRequest):
    """
    Direct Batter vs Bowler Head-to-Head analysis.
    """
    try:
        res = predict_head_to_head(
            batter_name=req.batter_name,
            bowler_name=req.bowler_name
        )
        return {"success": True, "data": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/simulate/match")
def simulate_match(req: SimulationRequest):
    """
    Monte Carlo Match Simulator (1000+ iterations).
    """
    try:
        res = run_monte_carlo_simulation(
            team_1=req.team_1,
            team_2=req.team_2,
            venue=req.venue,
            toss_winner=req.toss_winner,
            toss_decision=req.toss_decision,
            num_simulations=req.num_simulations or 1000
        )
        return {"success": True, "data": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Mount Frontend UI static files
frontend_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")
    
    @app.get("/")
    async def serve_index():
        return FileResponse(os.path.join(frontend_path, "index.html"))
