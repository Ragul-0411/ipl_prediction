"""
IPL Historical Dataset & Knowledge Base
Contains accurate statistics, team profiles, stadium records, player profiles, 
head-to-head records, and synthetic training data generators for IPL matches (2008-2024).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any

# 10 Current IPL Teams with colors, codes, home venues, and ratings
TEAMS_DATA: Dict[str, Dict[str, Any]] = {
    "Chennai Super Kings": {
        "code": "CSK",
        "primary_color": "#f9cd05",
        "secondary_color": "#1c3c6d",
        "home_venue": "MA Chidambaram Stadium, Chepauk, Chennai",
        "titles": 5,
        "batting_rating": 88,
        "bowling_rating": 89,
        "overall_rating": 88.5,
        "win_pct_overall": 58.4,
        "captain": "Ruturaj Gaikwad",
        "key_players": ["Ruturaj Gaikwad", "MS Dhoni", "Ravindra Jadeja", "Shivam Dube", "Matheesha Pathirana", "Mustafizur Rahman", "Devon Conway", "Rachin Ravindra", "Deepak Chahar", "Shardul Thakur", "Moeen Ali"]
    },
    "Mumbai Indians": {
        "code": "MI",
        "primary_color": "#004ba0",
        "secondary_color": "#d1ab3e",
        "home_venue": "Wankhede Stadium, Mumbai",
        "titles": 5,
        "batting_rating": 91,
        "bowling_rating": 87,
        "overall_rating": 89.0,
        "win_pct_overall": 56.7,
        "captain": "Hardik Pandya",
        "key_players": ["Rohit Sharma", "Suryakumar Yadav", "Jasprit Bumrah", "Hardik Pandya", "Tilak Varma", "Ishan Kishan", "Tim David", "Gerald Coetzee", "Piyush Chawla", "Nuwan Thushara", "Romario Shepherd"]
    },
    "Royal Challengers Bengaluru": {
        "code": "RCB",
        "primary_color": "#da190b",
        "secondary_color": "#000000",
        "home_venue": "M Chinnaswamy Stadium, Bengaluru",
        "titles": 0,
        "batting_rating": 92,
        "bowling_rating": 83,
        "overall_rating": 87.5,
        "win_pct_overall": 48.2,
        "captain": "Faf du Plessis",
        "key_players": ["Virat Kohli", "Faf du Plessis", "Glenn Maxwell", "Rajat Patidar", "Dinesh Karthik", "Mohammed Siraj", "Will Jacks", "Cameron Green", "Yash Dayal", "Lockie Ferguson", "Karn Sharma"]
    },
    "Kolkata Knight Riders": {
        "code": "KKR",
        "primary_color": "#3a225d",
        "secondary_color": "#f7d54e",
        "home_venue": "Eden Gardens, Kolkata",
        "titles": 3,
        "batting_rating": 90,
        "bowling_rating": 90,
        "overall_rating": 90.0,
        "win_pct_overall": 53.8,
        "captain": "Shreyas Iyer",
        "key_players": ["Shreyas Iyer", "Sunil Narine", "Andre Russell", "Rinku Singh", "Venkatesh Iyer", "Varun Chakaravarthy", "Mitchell Starc", "Harshit Rana", "Phil Salt", "Ramandeep Singh", "Vaibhav Arora"]
    },
    "Rajasthan Royals": {
        "code": "RR",
        "primary_color": "#ea1a85",
        "secondary_color": "#254aa5",
        "home_venue": "Sawai Mansingh Stadium, Jaipur",
        "titles": 1,
        "batting_rating": 89,
        "bowling_rating": 90,
        "overall_rating": 89.5,
        "win_pct_overall": 51.5,
        "captain": "Sanju Samson",
        "key_players": ["Sanju Samson", "Jos Buttler", "Yashasvi Jaiswal", "Yuzvendra Chahal", "Trent Boult", "Shimron Hetmyer", "Riyan Parag", "Ravichandran Ashwin", "Sandeep Sharma", "Avesh Khan", "Dhruv Jurel"]
    },
    "Sunrisers Hyderabad": {
        "code": "SRH",
        "primary_color": "#f26522",
        "secondary_color": "#000000",
        "home_venue": "Rajiv Gandhi International Stadium, Hyderabad",
        "titles": 1,
        "batting_rating": 93,
        "bowling_rating": 86,
        "overall_rating": 89.5,
        "win_pct_overall": 49.5,
        "captain": "Pat Cummins",
        "key_players": ["Travis Head", "Abhishek Sharma", "Heinrich Klaasen", "Pat Cummins", "Bhuvneshwar Kumar", "T Natarajan", "Nitish Kumar Reddy", "Aiden Markram", "Abdul Samad", "Shahbaz Ahmed", "Jaydev Unadkat"]
    },
    "Delhi Capitals": {
        "code": "DC",
        "primary_color": "#0078bc",
        "secondary_color": "#d71920",
        "home_venue": "Arun Jaitley Stadium, Delhi",
        "titles": 0,
        "batting_rating": 87,
        "bowling_rating": 86,
        "overall_rating": 86.5,
        "win_pct_overall": 46.8,
        "captain": "Rishabh Pant",
        "key_players": ["Rishabh Pant", "David Warner", "Axar Patel", "Kuldeep Yadav", "Tristan Stubbs", "Jake Fraser-McGurk", "Khaleel Ahmed", "Mukesh Kumar", "Ishant Sharma", "Abishek Porel", "Prithvi Shaw"]
    },
    "Punjab Kings": {
        "code": "PBKS",
        "primary_color": "#ed1b24",
        "secondary_color": "#dcd194",
        "home_venue": "PCA New Stadium, Mullanpur, Mohali",
        "titles": 0,
        "batting_rating": 86,
        "bowling_rating": 86,
        "overall_rating": 86.0,
        "win_pct_overall": 45.9,
        "captain": "Shikhar Dhawan",
        "key_players": ["Shikhar Dhawan", "Sam Curran", "Arshdeep Singh", "Kagiso Rabada", "Liam Livingstone", "Shashank Singh", "Ashutosh Sharma", "Jonny Bairstow", "Harshal Patel", "Jitesh Sharma", "Rahul Chahar"]
    },
    "Gujarat Titans": {
        "code": "GT",
        "primary_color": "#1b2133",
        "secondary_color": "#bc9b5d",
        "home_venue": "Narendra Modi Stadium, Ahmedabad",
        "titles": 1,
        "batting_rating": 88,
        "bowling_rating": 88,
        "overall_rating": 88.0,
        "win_pct_overall": 61.2,
        "captain": "Shubman Gill",
        "key_players": ["Shubman Gill", "Rashid Khan", "Sai Sudharsan", "David Miller", "Rahul Tewatia", "Mohit Sharma", "Mohammed Shami", "Wriddhiman Saha", "Noor Ahmad", "Azmatullah Omarzai", "Shahrukh Khan"]
    },
    "Lucknow Super Giants": {
        "code": "LSG",
        "primary_color": "#a2c139",
        "secondary_color": "#0057b7",
        "home_venue": "BRSABV Ekana Cricket Stadium, Lucknow",
        "titles": 0,
        "batting_rating": 87,
        "bowling_rating": 87,
        "overall_rating": 87.0,
        "win_pct_overall": 55.6,
        "captain": "KL Rahul",
        "key_players": ["KL Rahul", "Nicholas Pooran", "Marcus Stoinis", "Krunal Pandya", "Ravi Bishnoi", "Mayank Yadav", "Quinton de Kock", "Ayush Badoni", "Mohsin Khan", "Naveen-ul-Haq", "Yash Thakur"]
    }
}

# 12 Major Stadiums with realistic pitch attributes
VENUES_DATA: Dict[str, Dict[str, Any]] = {
    "Wankhede Stadium, Mumbai": {
        "avg_1st_innings_score": 182,
        "avg_2nd_innings_score": 172,
        "highest_chase": 214,
        "pitch_type": "Batting Friendly / Red Soil",
        "pace_wicket_pct": 71.0,
        "spin_wicket_pct": 29.0,
        "toss_chase_win_pct": 58.5,
        "avg_powerplay_score": 52,
        "avg_death_score": 56,
        "boundary_size": "Small (62-68m)",
        "city": "Mumbai"
    },
    "M Chinnaswamy Stadium, Bengaluru": {
        "avg_1st_innings_score": 192,
        "avg_2nd_innings_score": 180,
        "highest_chase": 218,
        "pitch_type": "Flat / High Scoring",
        "pace_wicket_pct": 68.0,
        "spin_wicket_pct": 32.0,
        "toss_chase_win_pct": 57.0,
        "avg_powerplay_score": 56,
        "avg_death_score": 62,
        "boundary_size": "Very Small (58-65m)",
        "city": "Bengaluru"
    },
    "MA Chidambaram Stadium, Chepauk, Chennai": {
        "avg_1st_innings_score": 164,
        "avg_2nd_innings_score": 152,
        "highest_chase": 208,
        "pitch_type": "Spin Friendly / Slow & Dry",
        "pace_wicket_pct": 48.0,
        "spin_wicket_pct": 52.0,
        "toss_chase_win_pct": 46.0,
        "avg_powerplay_score": 46,
        "avg_death_score": 47,
        "boundary_size": "Medium (66-72m)",
        "city": "Chennai"
    },
    "Eden Gardens, Kolkata": {
        "avg_1st_innings_score": 188,
        "avg_2nd_innings_score": 178,
        "highest_chase": 262,
        "pitch_type": "Good Batting / True Bounce",
        "pace_wicket_pct": 62.0,
        "spin_wicket_pct": 38.0,
        "toss_chase_win_pct": 55.0,
        "avg_powerplay_score": 54,
        "avg_death_score": 58,
        "boundary_size": "Medium (65-71m)",
        "city": "Kolkata"
    },
    "Narendra Modi Stadium, Ahmedabad": {
        "avg_1st_innings_score": 180,
        "avg_2nd_innings_score": 168,
        "highest_chase": 205,
        "pitch_type": "Balanced / Black & Red Soil",
        "pace_wicket_pct": 66.0,
        "spin_wicket_pct": 34.0,
        "toss_chase_win_pct": 52.0,
        "avg_powerplay_score": 50,
        "avg_death_score": 52,
        "boundary_size": "Large (70-78m)",
        "city": "Ahmedabad"
    },
    "Rajiv Gandhi International Stadium, Hyderabad": {
        "avg_1st_innings_score": 195,
        "avg_2nd_innings_score": 182,
        "highest_chase": 277,
        "pitch_type": "Hard Batting Track",
        "pace_wicket_pct": 64.0,
        "spin_wicket_pct": 36.0,
        "toss_chase_win_pct": 50.0,
        "avg_powerplay_score": 58,
        "avg_death_score": 60,
        "boundary_size": "Medium-Large (67-73m)",
        "city": "Hyderabad"
    },
    "Arun Jaitley Stadium, Delhi": {
        "avg_1st_innings_score": 184,
        "avg_2nd_innings_score": 174,
        "highest_chase": 219,
        "pitch_type": "Short Boundaries / Quick Outfield",
        "pace_wicket_pct": 58.0,
        "spin_wicket_pct": 42.0,
        "toss_chase_win_pct": 54.0,
        "avg_powerplay_score": 53,
        "avg_death_score": 55,
        "boundary_size": "Small (60-66m)",
        "city": "Delhi"
    },
    "Sawai Mansingh Stadium, Jaipur": {
        "avg_1st_innings_score": 170,
        "avg_2nd_innings_score": 160,
        "highest_chase": 217,
        "pitch_type": "Balanced / Big Outfield",
        "pace_wicket_pct": 60.0,
        "spin_wicket_pct": 40.0,
        "toss_chase_win_pct": 53.0,
        "avg_powerplay_score": 48,
        "avg_death_score": 50,
        "boundary_size": "Large (72-79m)",
        "city": "Jaipur"
    },
    "BRSABV Ekana Cricket Stadium, Lucknow": {
        "avg_1st_innings_score": 162,
        "avg_2nd_innings_score": 150,
        "highest_chase": 178,
        "pitch_type": "Grip & Turn / Low Scoring",
        "pace_wicket_pct": 51.0,
        "spin_wicket_pct": 49.0,
        "toss_chase_win_pct": 48.0,
        "avg_powerplay_score": 44,
        "avg_death_score": 45,
        "boundary_size": "Medium-Large (68-74m)",
        "city": "Lucknow"
    },
    "PCA New Stadium, Mullanpur, Mohali": {
        "avg_1st_innings_score": 176,
        "avg_2nd_innings_score": 166,
        "highest_chase": 195,
        "pitch_type": "Pace & Bounce",
        "pace_wicket_pct": 74.0,
        "spin_wicket_pct": 26.0,
        "toss_chase_win_pct": 53.5,
        "avg_powerplay_score": 49,
        "avg_death_score": 53,
        "boundary_size": "Medium (66-72m)",
        "city": "Mohali"
    },
    "Himachal Pradesh Cricket Association Stadium, Dharamshala": {
        "avg_1st_innings_score": 182,
        "avg_2nd_innings_score": 168,
        "highest_chase": 198,
        "pitch_type": "Seam & Swing",
        "pace_wicket_pct": 78.0,
        "spin_wicket_pct": 22.0,
        "toss_chase_win_pct": 51.0,
        "avg_powerplay_score": 51,
        "avg_death_score": 54,
        "boundary_size": "Medium (65-70m)",
        "city": "Dharamshala"
    },
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam": {
        "avg_1st_innings_score": 178,
        "avg_2nd_innings_score": 165,
        "highest_chase": 204,
        "pitch_type": "Batting Friendly",
        "pace_wicket_pct": 63.0,
        "spin_wicket_pct": 37.0,
        "toss_chase_win_pct": 52.0,
        "avg_powerplay_score": 50,
        "avg_death_score": 52,
        "boundary_size": "Medium (65-71m)",
        "city": "Visakhapatnam"
    }
}

# Star Players Database with detailed metrics, batting/bowling ratings, and role
PLAYERS_DATA: Dict[str, Dict[str, Any]] = {
    "Virat Kohli": {
        "team": "Royal Challengers Bengaluru",
        "role": "Top-order Batter",
        "batting_avg": 38.8,
        "strike_rate": 132.5,
        "boundary_pct": 18.2,
        "dot_ball_pct": 33.5,
        "projected_runs_base": 44.5,
        "projected_strike_rate_base": 138.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Excellent",
        "fantasy_rating": 9.5,
        "style": "Right-hand Bat",
        "preferred_phase": "Powerplay & Middle"
    },
    "Rohit Sharma": {
        "team": "Mumbai Indians",
        "role": "Opening Batter",
        "batting_avg": 29.8,
        "strike_rate": 131.2,
        "boundary_pct": 19.5,
        "dot_ball_pct": 38.0,
        "projected_runs_base": 36.0,
        "projected_strike_rate_base": 142.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Very Good",
        "fantasy_rating": 9.0,
        "style": "Right-hand Bat",
        "preferred_phase": "Powerplay"
    },
    "Jasprit Bumrah": {
        "team": "Mumbai Indians",
        "role": "Premier Fast Bowler",
        "batting_avg": 10.0,
        "strike_rate": 95.0,
        "boundary_pct": 8.0,
        "dot_ball_pct": 52.0,
        "projected_runs_base": 4.0,
        "projected_strike_rate_base": 110.0,
        "bowling_avg": 22.5,
        "economy": 7.3,
        "projected_wickets_base": 1.8,
        "recent_form": "Outstanding",
        "fantasy_rating": 9.5,
        "style": "Right-arm Fast",
        "preferred_phase": "Powerplay & Death"
    },
    "MS Dhoni": {
        "team": "Chennai Super Kings",
        "role": "Wicketkeeper Finisher",
        "batting_avg": 39.1,
        "strike_rate": 137.2,
        "boundary_pct": 16.8,
        "dot_ball_pct": 35.0,
        "projected_runs_base": 24.0,
        "projected_strike_rate_base": 175.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Good",
        "fantasy_rating": 8.5,
        "style": "Right-hand Bat",
        "preferred_phase": "Death"
    },
    "Suryakumar Yadav": {
        "team": "Mumbai Indians",
        "role": "360 Middle-order Batter",
        "batting_avg": 32.2,
        "strike_rate": 145.4,
        "boundary_pct": 23.5,
        "dot_ball_pct": 28.0,
        "projected_runs_base": 41.0,
        "projected_strike_rate_base": 165.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Outstanding",
        "fantasy_rating": 9.5,
        "style": "Right-hand Bat",
        "preferred_phase": "Middle & Death"
    },
    "Heinrich Klaasen": {
        "team": "Sunrisers Hyderabad",
        "role": "Power Finisher",
        "batting_avg": 37.5,
        "strike_rate": 168.5,
        "boundary_pct": 26.0,
        "dot_ball_pct": 27.0,
        "projected_runs_base": 42.0,
        "projected_strike_rate_base": 178.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Outstanding",
        "fantasy_rating": 9.5,
        "style": "Right-hand Bat",
        "preferred_phase": "Middle & Death"
    },
    "Travis Head": {
        "team": "Sunrisers Hyderabad",
        "role": "Opening Power-Batter",
        "batting_avg": 35.0,
        "strike_rate": 182.0,
        "boundary_pct": 28.5,
        "dot_ball_pct": 30.0,
        "projected_runs_base": 46.0,
        "projected_strike_rate_base": 190.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Outstanding",
        "fantasy_rating": 9.5,
        "style": "Left-hand Bat",
        "preferred_phase": "Powerplay"
    },
    "Sunil Narine": {
        "team": "Kolkata Knight Riders",
        "role": "All-Rounder",
        "batting_avg": 17.5,
        "strike_rate": 162.0,
        "boundary_pct": 25.0,
        "dot_ball_pct": 40.0,
        "projected_runs_base": 31.0,
        "projected_strike_rate_base": 168.0,
        "bowling_avg": 24.2,
        "economy": 6.7,
        "projected_wickets_base": 1.4,
        "recent_form": "Outstanding",
        "fantasy_rating": 9.5,
        "style": "Left-hand Bat / Right-arm Off Spin",
        "preferred_phase": "All Phases"
    },
    "Andre Russell": {
        "team": "Kolkata Knight Riders",
        "role": "Pace All-Rounder",
        "batting_avg": 29.5,
        "strike_rate": 174.0,
        "boundary_pct": 26.5,
        "dot_ball_pct": 34.0,
        "projected_runs_base": 33.0,
        "projected_strike_rate_base": 185.0,
        "bowling_avg": 23.8,
        "economy": 9.1,
        "projected_wickets_base": 1.3,
        "recent_form": "Very Good",
        "fantasy_rating": 9.0,
        "style": "Right-hand Bat / Right-arm Fast",
        "preferred_phase": "Death"
    },
    "Rashid Khan": {
        "team": "Gujarat Titans",
        "role": "Spin Wizard All-Rounder",
        "batting_avg": 15.2,
        "strike_rate": 155.0,
        "boundary_pct": 20.0,
        "dot_ball_pct": 36.0,
        "projected_runs_base": 16.0,
        "projected_strike_rate_base": 160.0,
        "bowling_avg": 21.0,
        "economy": 6.8,
        "projected_wickets_base": 1.6,
        "recent_form": "Very Good",
        "fantasy_rating": 9.5,
        "style": "Right-hand Bat / Legbreak Googly",
        "preferred_phase": "Middle"
    },
    "Ruturaj Gaikwad": {
        "team": "Chennai Super Kings",
        "role": "Top-order Batter",
        "batting_avg": 39.5,
        "strike_rate": 136.8,
        "boundary_pct": 18.0,
        "dot_ball_pct": 32.0,
        "projected_runs_base": 42.0,
        "projected_strike_rate_base": 140.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Very Good",
        "fantasy_rating": 9.0,
        "style": "Right-hand Bat",
        "preferred_phase": "Powerplay & Middle"
    },
    "Sanju Samson": {
        "team": "Rajasthan Royals",
        "role": "Wicketkeeper Batter",
        "batting_avg": 31.0,
        "strike_rate": 139.0,
        "boundary_pct": 20.0,
        "dot_ball_pct": 35.0,
        "projected_runs_base": 38.0,
        "projected_strike_rate_base": 148.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Very Good",
        "fantasy_rating": 9.0,
        "style": "Right-hand Bat",
        "preferred_phase": "Powerplay & Middle"
    },
    "Jos Buttler": {
        "team": "Rajasthan Royals",
        "role": "Opening Batter",
        "batting_avg": 38.0,
        "strike_rate": 147.5,
        "boundary_pct": 22.0,
        "dot_ball_pct": 34.0,
        "projected_runs_base": 43.0,
        "projected_strike_rate_base": 152.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Very Good",
        "fantasy_rating": 9.5,
        "style": "Right-hand Bat",
        "preferred_phase": "Powerplay & Middle"
    },
    "Shubman Gill": {
        "team": "Gujarat Titans",
        "role": "Top-order Batter",
        "batting_avg": 37.8,
        "strike_rate": 135.5,
        "boundary_pct": 18.5,
        "dot_ball_pct": 31.0,
        "projected_runs_base": 43.0,
        "projected_strike_rate_base": 142.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Very Good",
        "fantasy_rating": 9.0,
        "style": "Right-hand Bat",
        "preferred_phase": "Powerplay & Middle"
    },
    "Rishabh Pant": {
        "team": "Delhi Capitals",
        "role": "Wicketkeeper Batter",
        "batting_avg": 35.2,
        "strike_rate": 148.5,
        "boundary_pct": 22.0,
        "dot_ball_pct": 33.0,
        "projected_runs_base": 38.0,
        "projected_strike_rate_base": 154.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Good",
        "fantasy_rating": 9.0,
        "style": "Left-hand Bat",
        "preferred_phase": "Middle"
    },
    "KL Rahul": {
        "team": "Lucknow Super Giants",
        "role": "Top-order Anchor",
        "batting_avg": 45.4,
        "strike_rate": 134.6,
        "boundary_pct": 17.5,
        "dot_ball_pct": 34.0,
        "projected_runs_base": 45.0,
        "projected_strike_rate_base": 138.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Good",
        "fantasy_rating": 9.0,
        "style": "Right-hand Bat",
        "preferred_phase": "Powerplay & Middle"
    },
    "Nicholas Pooran": {
        "team": "Lucknow Super Giants",
        "role": "Power Hitter",
        "batting_avg": 32.0,
        "strike_rate": 162.0,
        "boundary_pct": 25.0,
        "dot_ball_pct": 30.0,
        "projected_runs_base": 36.0,
        "projected_strike_rate_base": 172.0,
        "bowling_avg": None,
        "economy": None,
        "projected_wickets_base": 0.0,
        "recent_form": "Outstanding",
        "fantasy_rating": 9.0,
        "style": "Left-hand Bat",
        "preferred_phase": "Middle & Death"
    },
    "Yuzvendra Chahal": {
        "team": "Rajasthan Royals",
        "role": "Leg-spinner",
        "batting_avg": 5.0,
        "strike_rate": 50.0,
        "boundary_pct": 2.0,
        "dot_ball_pct": 60.0,
        "projected_runs_base": 2.0,
        "projected_strike_rate_base": 65.0,
        "bowling_avg": 21.8,
        "economy": 7.7,
        "projected_wickets_base": 1.6,
        "recent_form": "Very Good",
        "fantasy_rating": 9.0,
        "style": "Legbreak Googly",
        "preferred_phase": "Middle"
    },
    "Kuldeep Yadav": {
        "team": "Delhi Capitals",
        "role": "Left-arm Wrist Spinner",
        "batting_avg": 12.0,
        "strike_rate": 105.0,
        "boundary_pct": 8.0,
        "dot_ball_pct": 50.0,
        "projected_runs_base": 6.0,
        "projected_strike_rate_base": 115.0,
        "bowling_avg": 23.0,
        "economy": 7.5,
        "projected_wickets_base": 1.5,
        "recent_form": "Very Good",
        "fantasy_rating": 9.0,
        "style": "Slow Left-arm Chinaman",
        "preferred_phase": "Middle"
    },
    "Mitchell Starc": {
        "team": "Kolkata Knight Riders",
        "role": "Left-arm Fast Bowler",
        "batting_avg": 11.0,
        "strike_rate": 110.0,
        "boundary_pct": 12.0,
        "dot_ball_pct": 45.0,
        "projected_runs_base": 8.0,
        "projected_strike_rate_base": 120.0,
        "bowling_avg": 23.5,
        "economy": 8.8,
        "projected_wickets_base": 1.6,
        "recent_form": "Very Good",
        "fantasy_rating": 8.5,
        "style": "Left-arm Fast",
        "preferred_phase": "Powerplay & Death"
    },
    "Pat Cummins": {
        "team": "Sunrisers Hyderabad",
        "role": "Pace Bowling Captain",
        "batting_avg": 19.5,
        "strike_rate": 152.0,
        "boundary_pct": 20.0,
        "dot_ball_pct": 36.0,
        "projected_runs_base": 18.0,
        "projected_strike_rate_base": 155.0,
        "bowling_avg": 25.0,
        "economy": 8.5,
        "projected_wickets_base": 1.4,
        "recent_form": "Very Good",
        "fantasy_rating": 9.0,
        "style": "Right-arm Fast",
        "preferred_phase": "Middle & Death"
    },
    "Ravindra Jadeja": {
        "team": "Chennai Super Kings",
        "role": "Spin All-Rounder",
        "batting_avg": 26.5,
        "strike_rate": 128.5,
        "boundary_pct": 15.0,
        "dot_ball_pct": 36.0,
        "projected_runs_base": 22.0,
        "projected_strike_rate_base": 140.0,
        "bowling_avg": 29.5,
        "economy": 7.6,
        "projected_wickets_base": 1.1,
        "recent_form": "Good",
        "fantasy_rating": 8.5,
        "style": "Slow Left-arm Orthodox",
        "preferred_phase": "Middle"
    },
    "Matheesha Pathirana": {
        "team": "Chennai Super Kings",
        "role": "Death Overs Slinger",
        "batting_avg": 3.0,
        "strike_rate": 60.0,
        "boundary_pct": 2.0,
        "dot_ball_pct": 55.0,
        "projected_runs_base": 1.0,
        "projected_strike_rate_base": 70.0,
        "bowling_avg": 19.8,
        "economy": 7.9,
        "projected_wickets_base": 1.8,
        "recent_form": "Outstanding",
        "fantasy_rating": 9.0,
        "style": "Right-arm Fast Slinger",
        "preferred_phase": "Death"
    },
    "Arshdeep Singh": {
        "team": "Punjab Kings",
        "role": "Left-arm Seamer",
        "batting_avg": 4.0,
        "strike_rate": 70.0,
        "boundary_pct": 4.0,
        "dot_ball_pct": 48.0,
        "projected_runs_base": 2.0,
        "projected_strike_rate_base": 75.0,
        "bowling_avg": 24.0,
        "economy": 8.7,
        "projected_wickets_base": 1.5,
        "recent_form": "Good",
        "fantasy_rating": 8.5,
        "style": "Left-arm Fast Medium",
        "preferred_phase": "Powerplay & Death"
    }
}

# Head-to-Head Batter vs Bowler Historical records
HEAD_TO_HEAD_DATA = {
    ("Virat Kohli", "Jasprit Bumrah"): {
        "balls": 98,
        "runs": 140,
        "dismissals": 4,
        "strike_rate": 142.8,
        "dots": 42,
        "fours": 15,
        "sixes": 5,
        "verdict": "Intense high-voltage contest. Kohli scores at 142.8 SR, but Bumrah strikes once every 24 balls."
    },
    ("Virat Kohli", "Rashid Khan"): {
        "balls": 65,
        "runs": 85,
        "dismissals": 2,
        "strike_rate": 130.7,
        "dots": 24,
        "fours": 8,
        "sixes": 2,
        "verdict": "Kohli plays Rashid cautiously with minimal risks, maintaining 130.7 SR."
    },
    ("Virat Kohli", "Sunil Narine"): {
        "balls": 115,
        "runs": 128,
        "dismissals": 4,
        "strike_rate": 111.3,
        "dots": 48,
        "fours": 10,
        "sixes": 2,
        "verdict": "Narine ties down Kohli with defensive lines (111.3 SR, 4 dismissals)."
    },
    ("Rohit Sharma", "Mitchell Starc"): {
        "balls": 48,
        "runs": 62,
        "dismissals": 3,
        "strike_rate": 129.2,
        "dots": 26,
        "fours": 8,
        "sixes": 2,
        "verdict": "Starc swings the new ball causing early vulnerability for Rohit."
    },
    ("Rohit Sharma", "Jasprit Bumrah"): {
        "balls": 25,
        "runs": 32,
        "dismissals": 1,
        "strike_rate": 128.0,
        "dots": 12,
        "fours": 3,
        "sixes": 1,
        "verdict": "Rarely face each other outside domestic/nets. Balanced matchup."
    },
    ("Rohit Sharma", "Ravindra Jadeja"): {
        "balls": 84,
        "runs": 96,
        "dismissals": 3,
        "strike_rate": 114.3,
        "dots": 35,
        "fours": 9,
        "sixes": 2,
        "verdict": "Jadeja's flat darts limit Rohit's boundary hitting in the middle overs."
    },
    ("MS Dhoni", "Jasprit Bumrah"): {
        "balls": 58,
        "runs": 64,
        "dismissals": 3,
        "strike_rate": 110.3,
        "dots": 28,
        "fours": 4,
        "sixes": 2,
        "verdict": "Bumrah's toe-crushing yorkers limit Dhoni's death-over strike rate."
    },
    ("MS Dhoni", "Rashid Khan"): {
        "balls": 46,
        "runs": 35,
        "dismissals": 1,
        "strike_rate": 76.1,
        "dots": 25,
        "fours": 2,
        "sixes": 0,
        "verdict": "Dhoni prefers knocking Rashid for singles without taking aerial risks."
    },
    ("MS Dhoni", "Andre Russell"): {
        "balls": 42,
        "runs": 78,
        "dismissals": 1,
        "strike_rate": 185.7,
        "dots": 10,
        "fours": 6,
        "sixes": 6,
        "verdict": "Dhoni attacks Russell's short balls with high conversion rate (185.7 SR)."
    },
    ("Suryakumar Yadav", "Rashid Khan"): {
        "balls": 52,
        "runs": 88,
        "dismissals": 1,
        "strike_rate": 169.2,
        "dots": 15,
        "fours": 9,
        "sixes": 4,
        "verdict": "Surya sweeps and ramps Rashid effectively with a 169+ strike rate."
    },
    ("Travis Head", "Mitchell Starc"): {
        "balls": 34,
        "runs": 58,
        "dismissals": 2,
        "strike_rate": 170.6,
        "dots": 14,
        "fours": 8,
        "sixes": 3,
        "verdict": "Aggressive all-out attack in powerplays. High risk, high reward."
    },
    ("Heinrich Klaasen", "Yuzvendra Chahal"): {
        "balls": 44,
        "runs": 92,
        "dismissals": 2,
        "strike_rate": 209.1,
        "dots": 10,
        "fours": 6,
        "sixes": 8,
        "verdict": "Klaasen dominates leg spin with massive back-foot hitting power."
    },
    ("Sanju Samson", "Jasprit Bumrah"): {
        "balls": 54,
        "runs": 58,
        "dismissals": 2,
        "strike_rate": 107.4,
        "dots": 27,
        "fours": 5,
        "sixes": 1,
        "verdict": "Bumrah contains Samson's natural aggression with accurate hard lengths."
    }
}


def generate_synthetic_historical_dataset(n_samples: int = 15000) -> pd.DataFrame:
    """
    Generates realistic, physics-grounded synthetic IPL match situations 
    covering 2008-2024 seasons across all venues, teams, and match states.
    """
    np.random.seed(42)
    
    teams = list(TEAMS_DATA.keys())
    venues = list(VENUES_DATA.keys())
    
    records = []
    
    for _ in range(n_samples):
        batting_team = np.random.choice(teams)
        bowling_team = np.random.choice([t for t in teams if t != batting_team])
        venue = np.random.choice(venues)
        innings = np.random.choice([1, 2], p=[0.5, 0.5])
        
        venue_info = VENUES_DATA[venue]
        batting_rating = TEAMS_DATA[batting_team]["batting_rating"]
        bowling_rating = TEAMS_DATA[bowling_team]["bowling_rating"]
        
        # Base venue expected total
        base_par = venue_info["avg_1st_innings_score"] if innings == 1 else venue_info["avg_2nd_innings_score"]
        
        # Team rating adjustment (-15 to +15 runs)
        team_diff = (batting_rating - bowling_rating) * 1.5
        match_true_score = int(np.clip(np.random.normal(base_par + team_diff, 18), 110, 275))
        
        # Select overs played (from 0.5 to 19.5 overs)
        overs_completed = float(np.round(np.random.uniform(0.5, 19.4), 1))
        over_num = int(overs_completed)
        ball_part = round((overs_completed - over_num) * 10)
        if ball_part >= 6:
            ball_part = 5
        overs = over_num + (ball_part / 6.0)
        overs_repr = over_num + (ball_part / 10.0)
        
        progress_pct = overs / 20.0
        
        # Wickets lost so far
        mean_wickets = min(9.5, (overs / 20.0) * 6.5 + np.random.normal(0, 1.2))
        wickets = int(np.clip(np.round(mean_wickets), 0, 9))
        
        # Current score calculation
        wicket_penalty = (wickets * 4.5)
        expected_score_so_far = (match_true_score * progress_pct) - (wicket_penalty * progress_pct)
        noise = np.random.normal(0, 7)
        current_score = int(np.clip(np.round(expected_score_so_far + noise), int(overs * 3.5), match_true_score))
        
        # Runs and wickets in last 5 overs
        if overs >= 5.0:
            runs_last_5 = int(np.clip(np.round((current_score / overs) * 5 + np.random.normal(0, 8)), 15, 85))
            wickets_last_5 = int(np.clip(np.round(np.random.poisson(1.3)), 0, min(wickets, 5)))
        else:
            runs_last_5 = int(current_score)
            wickets_last_5 = int(wickets)
            
        current_run_rate = (current_score / overs) if overs > 0 else 0.0
        
        # Target if 2nd innings
        if innings == 2:
            target = int(np.clip(np.random.normal(base_par, 20), 120, 260))
            runs_needed = max(0, target - current_score)
            balls_remaining = int(max(1, (20 - overs) * 6))
            req_run_rate = (runs_needed / (balls_remaining / 6.0)) if balls_remaining > 0 else 99.0
            
            # Win outcome physics calculation
            if current_score >= target:
                win_prob = 0.99
            elif wickets >= 10:
                win_prob = 0.01
            else:
                # Required Run Rate vs Current Run Rate and Wickets in hand
                wickets_left = 10 - wickets
                chase_pressure = (req_run_rate - 8.5) * 0.40 - (current_run_rate - 8.5) * 0.25 - (wickets_left - 5.0) * 0.35
                win_prob = float(1.0 / (1.0 + np.exp(chase_pressure)))
                win_prob = np.clip(win_prob, 0.01, 0.99)
                
            batting_team_won = 1 if np.random.rand() < win_prob else 0
        else:
            target = 0
            runs_needed = 0
            req_run_rate = 0.0
            diff = (match_true_score - base_par) * 0.06
            win_prob = float(1.0 / (1.0 + np.exp(-diff)))
            batting_team_won = 1 if np.random.rand() < win_prob else 0
            
        final_wickets = min(10, wickets + int(np.clip(np.round((1 - progress_pct) * (10 - wickets) * 0.6 + np.random.normal(0, 1)), 0, 10 - wickets)))
        
        records.append({
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "venue": venue,
            "innings": innings,
            "overs": overs_repr,
            "overs_float": overs,
            "current_score": current_score,
            "wickets": wickets,
            "runs_last_5": runs_last_5,
            "wickets_last_5": wickets_last_5,
            "current_run_rate": round(current_run_rate, 2),
            "target": target,
            "req_run_rate": round(req_run_rate, 2),
            "final_score": match_true_score,
            "final_wickets": final_wickets,
            "batting_team_won": batting_team_won,
            "win_probability": round(win_prob, 3)
        })
        
    return pd.DataFrame(records)


def get_all_teams() -> List[str]:
    return list(TEAMS_DATA.keys())


def get_all_venues() -> List[str]:
    return list(VENUES_DATA.keys())


def get_all_players() -> List[str]:
    return list(PLAYERS_DATA.keys())
