"""
Monte Carlo IPL Match Simulation Engine.
Runs 1,000+ full-match probabilistic simulations to generate score distributions,
win margin forecasts, ball-by-ball timeline, and Man of the Match projections.
"""

import numpy as np
from typing import Dict, Any, List, Optional
from backend.ml.dataset import TEAMS_DATA, VENUES_DATA, PLAYERS_DATA


def simulate_over(
    batting_rating: float,
    bowling_rating: float,
    venue_par: float,
    over_number: int,
    current_wickets: int
) -> Dict[str, Any]:
    """
    Simulates outcomes for 6 balls in an over based on phase, ratings, and match state.
    """
    # Phase multipliers
    if over_number <= 6:
        # Powerplay (overs 1-6)
        run_weight = [0.40, 0.28, 0.10, 0.02, 0.12, 0.0, 0.05, 0.03] # [0, 1, 2, 3, 4, 5, 6, W]
    elif over_number <= 15:
        # Middle (overs 7-15)
        run_weight = [0.35, 0.40, 0.12, 0.01, 0.07, 0.0, 0.03, 0.02]
    else:
        # Death (overs 16-20)
        run_weight = [0.28, 0.28, 0.12, 0.02, 0.14, 0.0, 0.10, 0.06]
        
    # Rating influence
    rating_ratio = batting_rating / bowling_rating
    venue_ratio = venue_par / 180.0
    
    # Adjust boundaries and wickets
    outcomes = [0, 1, 2, 3, 4, 5, 6, "W"]
    probs = np.array(run_weight, dtype=float)
    
    # Scale boundary and dot probabilities
    probs[4] *= rating_ratio * venue_ratio # 4s
    probs[6] *= rating_ratio * venue_ratio # 6s
    probs[7] *= (bowling_rating / batting_rating) * (1.0 + (current_wickets / 10.0) * 0.3) # Wickets
    probs = probs / probs.sum()
    
    over_runs = 0
    over_wickets = 0
    balls_log = []
    
    for b in range(1, 7):
        if current_wickets + over_wickets >= 10:
            break
        event = np.random.choice(outcomes, p=probs)
        if event == "W":
            over_wickets += 1
            balls_log.append("W")
        else:
            over_runs += int(event)
            balls_log.append(str(event))
            
    return {
        "over": over_number,
        "runs": over_runs,
        "wickets": over_wickets,
        "balls": balls_log
    }


def simulate_innings(
    batting_team: str,
    bowling_team: str,
    venue: str,
    innings_num: int,
    target: Optional[int] = None
) -> Dict[str, Any]:
    """
    Simulates a 20-over innings with over-by-over progression.
    """
    bat_rating = TEAMS_DATA.get(batting_team, {}).get("batting_rating", 88)
    bowl_rating = TEAMS_DATA.get(bowling_team, {}).get("bowling_rating", 88)
    venue_info = VENUES_DATA.get(venue, list(VENUES_DATA.values())[0])
    venue_par = venue_info.get("avg_1st_innings_score", 180)
    
    total_score = 0
    total_wickets = 0
    overs_log = []
    timeline = []
    
    for over in range(1, 21):
        if total_wickets >= 10:
            break
        if target is not None and total_score >= target:
            break
            
        over_result = simulate_over(bat_rating, bowl_rating, venue_par, over, total_wickets)
        total_score += over_result["runs"]
        total_wickets += over_result["wickets"]
        
        overs_log.append(over_result)
        timeline.append({
            "over": over,
            "score": total_score,
            "wickets": total_wickets,
            "over_runs": over_result["runs"],
            "over_wickets": over_result["wickets"],
            "balls": over_result["balls"]
        })
        
    return {
        "team": batting_team,
        "innings": innings_num,
        "total_score": total_score,
        "wickets": min(10, total_wickets),
        "overs_completed": len(timeline),
        "timeline": timeline
    }


def run_monte_carlo_simulation(
    team_1: str,
    team_2: str,
    venue: str,
    toss_winner: str,
    toss_decision: str, # "Bat" or "Bowl"
    num_simulations: int = 1000
) -> Dict[str, Any]:
    """
    Runs full Monte Carlo batch simulations between two teams.
    """
    if toss_decision.lower() == "bat":
        batting_first = toss_winner
        bowling_first = team_2 if toss_winner == team_1 else team_1
    else:
        bowling_first = toss_winner
        batting_first = team_2 if toss_winner == team_1 else team_1
        
    team_1_wins = 0
    team_2_wins = 0
    ties = 0
    
    inn1_scores = []
    inn2_scores = []
    
    # 1. Run Batch Simulations for statistical distribution
    for _ in range(num_simulations):
        inn1 = simulate_innings(batting_first, bowling_first, venue, 1)
        target = inn1["total_score"] + 1
        inn2 = simulate_innings(bowling_first, batting_first, venue, 2, target=target)
        
        inn1_scores.append(inn1["total_score"])
        inn2_scores.append(inn2["total_score"])
        
        if inn2["total_score"] >= target:
            # 2nd batting team won
            if bowling_first == team_1:
                team_1_wins += 1
            else:
                team_2_wins += 1
        elif inn2["total_score"] == inn1["total_score"]:
            ties += 1
        else:
            # 1st batting team won
            if batting_first == team_1:
                team_1_wins += 1
            else:
                team_2_wins += 1
                
    team_1_pct = round((team_1_wins / num_simulations) * 100, 1)
    team_2_pct = round((team_2_wins / num_simulations) * 100, 1)
    tie_pct = round((ties / num_simulations) * 100, 1)
    
    # 2. Detailed Single Representative Match Simulation for UI timeline display
    sample_inn1 = simulate_innings(batting_first, bowling_first, venue, 1)
    sample_target = sample_inn1["total_score"] + 1
    sample_inn2 = simulate_innings(bowling_first, batting_first, venue, 2, target=sample_target)
    
    if sample_inn2["total_score"] >= sample_target:
        sample_winner = bowling_first
        wickets_left = 10 - sample_inn2["wickets"]
        margin_text = f"{sample_winner} won by {wickets_left} wickets ({20 - sample_inn2['overs_completed']} overs to spare)"
    elif sample_inn2["total_score"] == sample_inn1["total_score"]:
        sample_winner = "Tie / Super Over"
        margin_text = "Match Tied! Super Over decided"
    else:
        sample_winner = batting_first
        margin_runs = sample_inn1["total_score"] - sample_inn2["total_score"]
        margin_text = f"{sample_winner} won by {margin_runs} runs"
        
    # Pick Top Performers for the simulated match
    top_batter = TEAMS_DATA.get(sample_winner, {}).get("key_players", ["Star Player"])[0]
    top_bowler = TEAMS_DATA.get(sample_winner, {}).get("key_players", ["Star Player"])[-1]
    
    # Score histogram distribution bins (e.g. <140, 140-160, 160-180, 180-200, 200+)
    score_bins = {
        "Below 150": int(np.sum(np.array(inn1_scores) < 150)),
        "150 - 169": int(np.sum((np.array(inn1_scores) >= 150) & (np.array(inn1_scores) < 170))),
        "170 - 189": int(np.sum((np.array(inn1_scores) >= 170) & (np.array(inn1_scores) < 190))),
        "190 - 209": int(np.sum((np.array(inn1_scores) >= 190) & (np.array(inn1_scores) < 210))),
        "210+": int(np.sum(np.array(inn1_scores) >= 210))
    }
    
    return {
        "team_1": team_1,
        "team_2": team_2,
        "venue": venue,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "batting_first": batting_first,
        "bowling_first": bowling_first,
        "num_simulations": num_simulations,
        "win_probabilities": {
            team_1: team_1_pct,
            team_2: team_2_pct,
            "Tie / Super Over": tie_pct
        },
        "favorite": team_1 if team_1_pct >= team_2_pct else team_2,
        "inn1_avg_score": int(round(float(np.mean(inn1_scores)))),
        "inn2_avg_score": int(round(float(np.mean(inn2_scores)))),
        "inn1_max_score": int(np.max(inn1_scores)),
        "inn1_min_score": int(np.min(inn1_scores)),
        "score_distribution_inn1": score_bins,
        "detailed_match_sample": {
            "innings_1": sample_inn1,
            "innings_2": sample_inn2,
            "winner": sample_winner,
            "margin": margin_text,
            "player_of_the_match": top_batter
        }
    }
