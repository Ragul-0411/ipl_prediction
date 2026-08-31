# 🏏 IPL Predict AI — Machine Learning Match & Player Prediction Platform

An end-to-end Machine Learning, Statistical Modeling, and Analytics Platform designed to predict **IPL Match Scores**, **Live Win Probabilities**, **Wicket Hazards**, **Player Fantasy Performances**, **Batter vs Bowler Matchups**, and **Monte Carlo Match Simulations** based on historical IPL data (2008–2024).

---

## 🚀 Key Features

1. **⚡ Live In-Play Match Score & Runs Predictor**:
   - Real-time dynamic prediction of the final projected score with confidence bands (e.g. `188 [178 - 198]`).
   - Phase-wise runs breakdown: **Powerplay (Overs 1-6)**, **Middle (Overs 7-15)**, and **Death (Overs 16-20)**.
   - Live Current Run Rate (CRR) vs Required Run Rate (RRR) and momentum tracking (Runs/Wickets in last 5 overs).

2. **🎯 Real-Time Win Probability Engine**:
   - Calibrated Gradient Boosting & probabilistic classifier computing live in-game and pre-match win percentages.
   - Generates an over-by-over Win Probability Progression curve chart.

3. **🛡️ Wicket Fall & Hazard Estimator**:
   - Predicts expected final wickets lost, next 2 overs wicket hazard percentage, and pitch-specific pace vs spin wicket split.

4. **🌟 Player Performance & Fantasy Impact Predictor**:
   - Predicts expected runs, strike rate, boundary counts (4s & 6s), bowler wickets, economy rate, and Dream11 fantasy points.
   - Probability estimators for milestones: **30+ Runs**, **50+ Runs**, **Century (100)**, and **2+ Wickets**.
   - Interactive radar attribute charts.

5. **⚔️ Batter vs Bowler Head-to-Head Arena**:
   - Direct historical matchup statistics between star batters and bowlers: balls faced, runs scored, dismissals, strike rate, dot ball %, and AI tactical verdicts.

6. **🎲 Monte Carlo Match Simulator**:
   - 1-Click execution of 1,000+ full-match probabilistic simulations.
   - Generates 1st innings score distribution histograms and an interactive ball-by-ball simulated scorecard timeline with Player of the Match awards.

7. **🏟️ Stadium Pitch & Venue Analytics**:
   - Comprehensive pitch reports for all 12 major IPL stadiums (Wankhede, Chinnaswamy, Chepauk, Eden Gardens, Narendra Modi Stadium, etc.).

---

## 🛠️ Architecture & Tech Stack

- **Machine Learning Core**: Python (`scikit-learn`, `numpy`, `pandas`, `joblib`, `scipy`)
  - Random Forest Regressor for Final Score & Runs.
  - Gradient Boosting Classifier for Match Win Probabilities.
  - Decision Trees & Poisson Regressors for Wickets.
- **Backend API**: `FastAPI` + `Uvicorn`
- **Frontend Dashboard**: HTML5, Cyber-Stadium CSS Design System, Vanilla JavaScript, Chart.js.

---

## 🏃 Quick Start

### 1. Start the Application
Run the single-command runner script:
```bash
python run.py
```

### 2. Access the Dashboard
Open your browser and navigate to:
```
http://127.0.0.1:8000
```

### 3. Interactive API Documentation
Interactive OpenAPI Swagger docs are available at:
```
http://127.0.0.1:8000/docs
```

---

## 🧪 Running Automated Tests

Run the complete test suite with `pytest`:
```bash
python -m pytest test_engine.py -v
```
