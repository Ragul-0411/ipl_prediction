"""
IPL Prediction Engine & Inference Service.
Provides high-level APIs for Score Prediction, Win Probability, 
Wicket Estimation, Player Fantasy Projections, and Batter vs Bowler Matchups.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

from backend.ml.dataset import (
    TEAMS_DATA, VENUES_DATA, PLAYERS_DATA, HEAD_TO_HEAD_DATA
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved_models")

_score_model = None
_win_model = None
_wicket_model = None


def load_models():
    global _score_model, _win_model, _wicket_model
    score_path = os.path.join(MODELS_DIR, "score_model.joblib")
    win_path = os.path.join(MODELS_DIR, "win_model.joblib")
    wicket_path = os.path.join(MODELS_DIR, "wicket_model.joblib")
    
    if os.path.exists(score_path):
        try:
            _score_model = joblib.load(score_path)
        except Exception as e:
            print(f"[Warning] Failed to load score model: {e}")
            
    if os.path.exists(win_path):
        try:
            _win_model = joblib.load(win_path)
        except Exception as e:
            print(f"[Warning] Failed to load win model: {e}")
            
    if os.path.exists(wicket_path):
        try:
            _wicket_model = joblib.load(wicket_path)
        except Exception as e:
            print(f"[Warning] Failed to load wicket model: {e}")


# Initialize model loading
load_models()


def predict_score(
    batting_team: str,
    bowling_team: str,
    venue: str,
    innings: int,
    overs: float,
    current_score: int,
    wickets: int,
    runs_last_5: int,
    wickets_last_5: int,
    pitch_condition: Optional[str] = "Normal"
) -> Dict[str, Any]:
    """
    Predicts final innings total, projected score range, and phase breakdowns.
    """
    global _score_model
    if _score_model is None:
        load_models()
        
    over_num = int(overs)
    ball_part = round((overs - over_num) * 10)
    if ball_part >= 6:
        ball_part = 5
    overs_float = over_num + (ball_part / 6.0)
    overs_float = max(0.1, min(19.5, overs_float))
    
    current_rr = (current_score / overs_float) if overs_float > 0 else 0.0
    
    venue_info = VENUES_DATA.get(venue, list(VENUES_DATA.values())[0])
    avg_venue_score = venue_info["avg_1st_innings_score"] if innings == 1 else venue_info["avg_2nd_innings_score"]
    
    predicted_score = None
    
    if _score_model is not None:
        try:
            input_df = pd.DataFrame([{
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "venue": venue,
                "innings": innings,
                "overs_float": overs_float,
                "current_score": current_score,
                "wickets": wickets,
                "runs_last_5": runs_last_5,
                "wickets_last_5": wickets_last_5,
                "current_run_rate": current_rr
            }])
            pred = _score_model.predict(input_df)[0]
            predicted_score = float(pred)
        except Exception as e:
            print(f"[Error in ML score model] {e}")
            predicted_score = None
            
    if predicted_score is None:
        rem_overs = max(0.0, 20.0 - overs_float)
        bat_rating = TEAMS_DATA.get(batting_team, {}).get("batting_rating", 85)
        bowl_rating = TEAMS_DATA.get(bowling_team, {}).get("bowling_rating", 85)
        
        momentum_rr = (runs_last_5 / 5.0) if overs_float >= 5.0 else current_rr
        wickets_in_hand = max(0, 10 - wickets)
        wickets_mult = 0.5 + 0.5 * (wickets_in_hand / 10.0)
        
        expected_future_rr = (0.5 * current_rr + 0.3 * (avg_venue_score / 20.0) + 0.2 * momentum_rr) * wickets_mult * (bat_rating / bowl_rating)
        predicted_score = current_score + (expected_future_rr * rem_overs)
        
    predicted_score = int(np.clip(round(predicted_score), current_score, 285))
    
    uncertainty = max(4, int(round(18 * (1.0 - (overs_float / 20.0)))))
    lower_bound = max(current_score, predicted_score - uncertainty)
    upper_bound = predicted_score + uncertainty
    
    pp_expected = int(round(venue_info.get("avg_powerplay_score", 52) * (TEAMS_DATA.get(batting_team, {}).get("batting_rating", 88) / 88.0)))
    death_expected = int(round(venue_info.get("avg_death_score", 55) * (TEAMS_DATA.get(batting_team, {}).get("batting_rating", 88) / 88.0)))
    middle_expected = max(30, predicted_score - pp_expected - death_expected)
    
    return {
        "projected_score": predicted_score,
        "score_range_min": lower_bound,
        "score_range_max": upper_bound,
        "current_run_rate": round(current_rr, 2),
        "projected_final_run_rate": round(predicted_score / 20.0, 2),
        "overs_remaining": round(20.0 - overs_float, 1),
        "phase_breakdown": {
            "powerplay_overs_1_6": pp_expected,
            "middle_overs_7_15": middle_expected,
            "death_overs_16_20": death_expected
        },
        "venue_average": avg_venue_score,
        "momentum_last_5": {
            "runs": runs_last_5,
            "wickets": wickets_last_5,
            "run_rate": round(runs_last_5 / 5.0, 2) if overs_float >= 5.0 else round(current_rr, 2)
        }
    }


def predict_win_probability(
    batting_team: str,
    bowling_team: str,
    venue: str,
    innings: int,
    overs: float,
    current_score: int,
    wickets: int,
    runs_last_5: int,
    wickets_last_5: int,
    target: int = 0
) -> Dict[str, Any]:
    """
    Computes live winning probability percentage and over-by-over historical worm curve.
    """
    global _win_model
    if _win_model is None:
        load_models()
        
    over_num = int(overs)
    ball_part = round((overs - over_num) * 10)
    if ball_part >= 6:
        ball_part = 5
    overs_float = over_num + (ball_part / 6.0)
    overs_float = max(0.1, min(19.5, overs_float))
    
    current_rr = (current_score / overs_float) if overs_float > 0 else 0.0
    runs_needed = max(0, target - current_score) if innings == 2 and target > 0 else 0
    balls_remaining = int(max(1, (20 - overs_float) * 6))
    req_rr = (runs_needed / (balls_remaining / 6.0)) if balls_remaining > 0 and innings == 2 else 0.0
    
    # In 2nd innings, calculate physics-calibrated probability
    if innings == 2 and target > 0:
        if current_score >= target:
            prob_batting = 0.99
        elif wickets >= 10:
            prob_batting = 0.01
        else:
            wickets_left = 10 - wickets
            # If current RR is high and RRR is low with wickets in hand, probability is high
            chase_pressure = (req_rr - 8.5) * 0.45 - (current_rr - 8.5) * 0.20 - (wickets_left - 5.0) * 0.35
            prob_batting = float(1.0 / (1.0 + np.exp(chase_pressure)))
            prob_batting = float(np.clip(prob_batting, 0.02, 0.98))
    else:
        # 1st innings ML or par comparison
        prob_batting = None
        if _win_model is not None:
            try:
                input_df = pd.DataFrame([{
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "venue": venue,
                    "innings": innings,
                    "overs_float": overs_float,
                    "current_score": current_score,
                    "wickets": wickets,
                    "runs_last_5": runs_last_5,
                    "wickets_last_5": wickets_last_5,
                    "current_run_rate": current_rr,
                    "target": target,
                    "req_run_rate": req_rr
                }])
                probs = _win_model.predict_proba(input_df)[0]
                prob_batting = float(probs[1])
            except Exception as e:
                print(f"[Error in ML win model] {e}")
                prob_batting = None
                
        if prob_batting is None:
            score_pred_data = predict_score(batting_team, bowling_team, venue, innings, overs, current_score, wickets, runs_last_5, wickets_last_5)
            proj = score_pred_data["projected_score"]
            par = score_pred_data["venue_average"]
            logit = (proj - par) * 0.05
            prob_batting = float(1.0 / (1.0 + np.exp(-logit)))
            
    prob_batting = float(np.clip(prob_batting, 0.02, 0.98))
    prob_bowling = round(1.0 - prob_batting, 3)
    prob_batting = round(prob_batting, 3)
    
    # Generate Win Probability Progression Curve across 20 overs
    curve = []
    step_overs = [0, 4, 6, 10, 15, round(overs_float, 1), 20]
    step_overs = sorted(list(set([o for o in step_overs if o <= 20])))
    
    for ov in step_overs:
        if ov <= overs_float:
            ratio = ov / max(0.1, overs_float)
            p = 0.5 + (prob_batting - 0.5) * ratio
        else:
            ratio = (ov - overs_float) / max(0.1, (20.0 - overs_float))
            final_p = 1.0 if prob_batting > 0.5 else 0.0
            p = prob_batting + (final_p - prob_batting) * ratio * 0.6
        curve.append({
            "over": ov,
            "batting_team_prob": round(float(np.clip(p, 0.01, 0.99)) * 100, 1),
            "bowling_team_prob": round((1.0 - float(np.clip(p, 0.01, 0.99))) * 100, 1)
        })
        
    return {
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "batting_team_win_pct": round(prob_batting * 100, 1),
        "bowling_team_win_pct": round(prob_bowling * 100, 1),
        "favorite_team": batting_team if prob_batting >= 0.5 else bowling_team,
        "required_run_rate": round(req_rr, 2) if innings == 2 else None,
        "runs_needed": runs_needed if innings == 2 else None,
        "balls_remaining": balls_remaining if innings == 2 else None,
        "win_probability_curve": curve
    }


def predict_wickets(
    batting_team: str,
    bowling_team: str,
    venue: str,
    innings: int,
    overs: float,
    current_score: int,
    wickets: int,
    runs_last_5: int,
    wickets_last_5: int
) -> Dict[str, Any]:
    """
    Predicts expected wickets lost, probability of wicket in next 2 overs, 
    and phase-wise wicket hazard rate.
    """
    global _wicket_model
    if _wicket_model is None:
        load_models()
        
    over_num = int(overs)
    ball_part = round((overs - over_num) * 10)
    if ball_part >= 6:
        ball_part = 5
    overs_float = over_num + (ball_part / 6.0)
    overs_float = max(0.1, min(19.5, overs_float))
    
    current_rr = (current_score / overs_float) if overs_float > 0 else 0.0
    
    pred_final_wickets = None
    if _wicket_model is not None:
        try:
            input_df = pd.DataFrame([{
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "venue": venue,
                "innings": innings,
                "overs_float": overs_float,
                "current_score": current_score,
                "wickets": wickets,
                "runs_last_5": runs_last_5,
                "wickets_last_5": wickets_last_5,
                "current_run_rate": current_rr
            }])
            pred_final_wickets = float(_wicket_model.predict(input_df)[0])
        except Exception as e:
            print(f"[Error in ML wicket model] {e}")
            pred_final_wickets = None
            
    if pred_final_wickets is None:
        rem_pct = (20.0 - overs_float) / 20.0
        pred_final_wickets = wickets + (10 - wickets) * rem_pct * 0.55
        
    pred_final_wickets = int(np.clip(round(pred_final_wickets), wickets, 10))
    expected_wickets_remaining = pred_final_wickets - wickets
    
    bowl_rating = TEAMS_DATA.get(bowling_team, {}).get("bowling_rating", 85)
    base_hazard = 0.28 * (bowl_rating / 85.0)
    if overs_float >= 16.0:
        base_hazard *= 1.4
    elif overs_float <= 6.0:
        base_hazard *= 1.15
    wicket_next_2_overs_pct = round(min(0.92, base_hazard * 1.8) * 100, 1)
    
    venue_info = VENUES_DATA.get(venue, list(VENUES_DATA.values())[0])
    
    return {
        "current_wickets": wickets,
        "projected_final_wickets": pred_final_wickets,
        "expected_wickets_remaining": expected_wickets_remaining,
        "wicket_probability_next_2_overs_pct": wicket_next_2_overs_pct,
        "pitch_pace_wicket_split_pct": venue_info.get("pace_wicket_pct", 65.0),
        "pitch_spin_wicket_split_pct": venue_info.get("spin_wicket_pct", 35.0),
        "expected_phase_wickets": {
            "powerplay_wickets": 1.4 if overs_float <= 6.0 else None,
            "middle_wickets": 2.5,
            "death_wickets": 3.1
        }
    }


def predict_player_performance(
    player_name: str,
    opposition_team: str,
    venue: str,
    pitch_condition: str = "Normal"
) -> Dict[str, Any]:
    """
    Predicts runs, boundaries, strike rate, wickets, economy, and fantasy points.
    """
    player = PLAYERS_DATA.get(player_name)
    if not player:
        return {
            "player_name": player_name,
            "role": "Batter / Bowler",
            "projected_runs": 28,
            "projected_strike_rate": 135.0,
            "boundary_pct": 18.0,
            "projected_wickets": 1.0,
            "projected_economy": 8.2,
            "fantasy_points_predicted": 45,
            "milestone_probabilities": {
                "score_30_plus": 48.0,
                "score_50_plus": 26.0,
                "score_100": 4.5,
                "take_2_plus_wickets": 28.0
            }
        }
        
    opp_bowl_rating = TEAMS_DATA.get(opposition_team, {}).get("bowling_rating", 88)
    opp_bat_rating = TEAMS_DATA.get(opposition_team, {}).get("batting_rating", 88)
    venue_info = VENUES_DATA.get(venue, list(VENUES_DATA.values())[0])
    
    venue_par = venue_info.get("avg_1st_innings_score", 180)
    venue_factor = venue_par / 180.0
    
    base_runs = player.get("projected_runs_base", 25.0)
    batting_factor = (88.0 / opp_bowl_rating) * venue_factor
    proj_runs = int(round(base_runs * batting_factor))
    
    base_sr = player.get("projected_strike_rate_base", 135.0)
    proj_sr = round(base_sr * (0.95 + 0.05 * venue_factor), 1)
    
    prob_30 = round(min(85.0, max(10.0, (proj_runs / 45.0) * 55.0)), 1)
    prob_50 = round(min(70.0, max(5.0, (proj_runs / 50.0) * 35.0)), 1)
    prob_100 = round(min(25.0, max(1.0, (proj_runs / 50.0) * 7.5)), 1)
    
    base_wickets = player.get("projected_wickets_base", 0.0)
    if base_wickets > 0:
        bowling_factor = (88.0 / opp_bat_rating)
        proj_wickets = round(base_wickets * bowling_factor, 1)
        base_econ = player.get("economy", 8.0)
        proj_econ = round(base_econ * (opp_bat_rating / 88.0) * (venue_factor ** 0.5), 1)
        prob_2_wkts = round(min(80.0, max(10.0, proj_wickets * 32.0)), 1)
    else:
        proj_wickets = 0.0
        proj_econ = None
        prob_2_wkts = 0.0
        
    fantasy_pts = int(
        proj_runs * 1.2 + 
        (15 if proj_runs >= 30 else 0) + 
        (25 if proj_runs >= 50 else 0) + 
        proj_wickets * 25 + 
        (15 if proj_wickets >= 2 else 0) +
        (12 if proj_sr >= 150 else 6)
    )
    
    return {
        "player_name": player_name,
        "team": player.get("team"),
        "role": player.get("role"),
        "style": player.get("style"),
        "recent_form": player.get("recent_form"),
        "preferred_phase": player.get("preferred_phase"),
        "projected_runs": proj_runs,
        "projected_strike_rate": proj_sr,
        "projected_boundaries": {
            "expected_fours": int(round(proj_runs * 0.12)),
            "expected_sixes": int(round(proj_runs * 0.06))
        },
        "projected_wickets": proj_wickets,
        "projected_economy": proj_econ,
        "fantasy_points_predicted": fantasy_pts,
        "milestone_probabilities": {
            "score_30_plus": prob_30,
            "score_50_plus": prob_50,
            "score_100": prob_100,
            "take_2_plus_wickets": prob_2_wkts
        }
    }


def predict_head_to_head(batter_name: str, bowler_name: str) -> Dict[str, Any]:
    """
    Returns batter vs bowler direct historical head-to-head records and AI verdict.
    """
    pair = (batter_name, bowler_name)
    if pair in HEAD_TO_HEAD_DATA:
        record = HEAD_TO_HEAD_DATA[pair]
        return {
            "batter": batter_name,
            "bowler": bowler_name,
            "balls_faced": record["balls"],
            "runs_scored": record["runs"],
            "dismissals": record["dismissals"],
            "strike_rate": record["strike_rate"],
            "dot_balls": record["dots"],
            "fours": record["fours"],
            "sixes": record["sixes"],
            "dismissal_rate_per_ball": round(record["dismissals"] / max(1, record["balls"]), 3),
            "verdict": record["verdict"]
        }
        
    batter = PLAYERS_DATA.get(batter_name, {})
    bowler = PLAYERS_DATA.get(bowler_name, {})
    
    b_sr = batter.get("strike_rate", 135.0)
    b_econ = bowler.get("economy", 8.0)
    b_bowl_avg = bowler.get("bowling_avg", 24.0)
    
    sim_balls = 36
    sim_sr = round((b_sr + (100 - b_econ * 8)) / 2.0, 1)
    sim_runs = int(round(sim_balls * (sim_sr / 100.0)))
    sim_dismissals = 1 if b_bowl_avg < 25 else 0
    
    verdict = f"{batter_name} faces {bowler_name} with an estimated strike rate of {sim_sr}."
    if sim_dismissals > 0:
        verdict += f" {bowler_name}'s disciplined line poses wicket threats."
    else:
        verdict += f" {batter_name} rotates strike effectively."
        
    return {
        "batter": batter_name,
        "bowler": bowler_name,
        "balls_faced": sim_balls,
        "runs_scored": sim_runs,
        "dismissals": sim_dismissals,
        "strike_rate": sim_sr,
        "dot_balls": int(round(sim_balls * 0.38)),
        "fours": int(round(sim_runs * 0.1)),
        "sixes": int(round(sim_runs * 0.04)),
        "dismissal_rate_per_ball": round(sim_dismissals / sim_balls, 3),
        "verdict": verdict
    }
