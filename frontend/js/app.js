/**
 * IPL PREDICT AI - CORE FRONTEND CONTROLLER
 * Handles tab navigation, API synchronization, live sliders, Chart.js graphs,
 * and Monte Carlo match simulations.
 */

const API_BASE = window.location.origin;

// State Store
let appData = {
  teams: {},
  venues: {},
  players: {},
  h2hPairs: []
};

// Chart Instances
let winProbChartInstance = null;
let playerRadarChartInstance = null;
let simHistogramChartInstance = null;
let liveUpdateTimer = null;

// Initialize on DOM Ready
document.addEventListener('DOMContentLoaded', async () => {
  setupTabNavigation();
  setupSliderListeners();
  await loadInitialData();
  populateDropdowns();
  initLivePrediction();
  renderVenuesGrid();
});

/* ==========================================================================
   NAVIGATION & TABS
   ========================================================================== */
function setupTabNavigation() {
  const tabs = document.querySelectorAll('.nav-tab');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      tabs.forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      
      tab.classList.add('active');
      const targetId = tab.getAttribute('data-tab');
      const targetPane = document.getElementById(targetId);
      if (targetPane) targetPane.classList.add('active');
    });
  });
}

/* ==========================================================================
   DATA LOADING & DROPDOWNS
   ========================================================================== */
async function loadInitialData() {
  try {
    const [teamsRes, venuesRes, playersRes, h2hRes] = await Promise.all([
      fetch(`${API_BASE}/api/data/teams`).then(r => r.json()),
      fetch(`${API_BASE}/api/data/venues`).then(r => r.json()),
      fetch(`${API_BASE}/api/data/players`).then(r => r.json()),
      fetch(`${API_BASE}/api/data/h2h-list`).then(r => r.json())
    ]);

    appData.teams = teamsRes;
    appData.venues = venuesRes;
    appData.players = playersRes;
    appData.h2hPairs = h2hRes;
  } catch (err) {
    console.error('Failed to load initial dataset from server:', err);
  }
}

function populateDropdowns() {
  const teamNames = Object.keys(appData.teams);
  const venueNames = Object.keys(appData.venues);
  const playerNames = Object.keys(appData.players);

  // Helper to fill select elements
  const fillSelect = (id, options, defaultIdx = 0) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = '';
    options.forEach((opt, idx) => {
      const option = document.createElement('option');
      option.value = opt;
      option.textContent = opt;
      if (idx === defaultIdx) option.selected = true;
      el.appendChild(option);
    });
  };

  // Live Match Selects
  fillSelect('live-batting-team', teamNames, 0); // CSK
  fillSelect('live-bowling-team', teamNames, 1); // MI
  fillSelect('live-venue', venueNames, 0);       // Wankhede

  // Pre-Match Selects
  fillSelect('pre-team-1', teamNames, 0);
  fillSelect('pre-team-2', teamNames, 1);
  fillSelect('pre-venue', venueNames, 0);
  fillSelect('pre-toss-winner', [teamNames[0], teamNames[1]], 0);

  // Update Pre-Match Toss Winner options when teams change
  const updatePreTossWinner = () => {
    const t1 = document.getElementById('pre-team-1').value;
    const t2 = document.getElementById('pre-team-2').value;
    fillSelect('pre-toss-winner', [t1, t2], 0);
  };
  document.getElementById('pre-team-1')?.addEventListener('change', updatePreTossWinner);
  document.getElementById('pre-team-2')?.addEventListener('change', updatePreTossWinner);

  // Player Selects
  fillSelect('player-select', playerNames, 0);
  fillSelect('player-opp-team', teamNames, 1);
  fillSelect('player-venue', venueNames, 1);

  // H2H Selects
  fillSelect('h2h-batter', playerNames, 0); // Virat Kohli
  fillSelect('h2h-bowler', playerNames, 2); // Jasprit Bumrah

  // Simulator Selects
  fillSelect('sim-team-1', teamNames, 2); // RCB
  fillSelect('sim-team-2', teamNames, 3); // KKR
  fillSelect('sim-venue', venueNames, 3);  // Eden Gardens
  fillSelect('sim-toss-winner', [teamNames[2], teamNames[3]], 0);

  const updateSimTossWinner = () => {
    const t1 = document.getElementById('sim-team-1').value;
    const t2 = document.getElementById('sim-team-2').value;
    fillSelect('sim-toss-winner', [t1, t2], 0);
  };
  document.getElementById('sim-team-1')?.addEventListener('change', updateSimTossWinner);
  document.getElementById('sim-team-2')?.addEventListener('change', updateSimTossWinner);
}

/* ==========================================================================
   LIVE MATCH PREDICTOR
   ========================================================================== */
function setupSliderListeners() {
  const sliders = [
    { id: 'slider-overs', valId: 'val-overs', decimals: 1 },
    { id: 'slider-score', valId: 'val-score', decimals: 0 },
    { id: 'slider-wickets', valId: 'val-wickets', decimals: 0 },
    { id: 'slider-runs-last5', valId: 'val-runs-last5', decimals: 0 },
    { id: 'slider-wickets-last5', valId: 'val-wickets-last5', decimals: 0 },
    { id: 'slider-target', valId: 'val-target', decimals: 0 }
  ];

  sliders.forEach(s => {
    const sliderEl = document.getElementById(s.id);
    const valEl = document.getElementById(s.valId);
    if (!sliderEl || !valEl) return;

    sliderEl.addEventListener('input', (e) => {
      const val = parseFloat(e.target.value);
      valEl.textContent = s.decimals > 0 ? val.toFixed(s.decimals) : Math.round(val);
      
      // Auto trigger live prediction with debounce
      clearTimeout(liveUpdateTimer);
      liveUpdateTimer = setTimeout(() => {
        triggerLivePrediction();
      }, 80);
    });
  });

  // Innings toggle
  const inn1Btn = document.getElementById('btn-inn-1');
  const inn2Btn = document.getElementById('btn-inn-2');
  const targetGroup = document.getElementById('target-form-group');

  if (inn1Btn && inn2Btn) {
    inn1Btn.addEventListener('click', () => {
      inn1Btn.classList.add('active');
      inn2Btn.classList.remove('active');
      if (targetGroup) targetGroup.style.display = 'none';
      triggerLivePrediction();
    });

    inn2Btn.addEventListener('click', () => {
      inn2Btn.classList.add('active');
      inn1Btn.classList.remove('active');
      if (targetGroup) targetGroup.style.display = 'block';
      triggerLivePrediction();
    });
  }

  // Select dropdown triggers
  ['live-batting-team', 'live-bowling-team', 'live-venue', 'live-pitch'].forEach(id => {
    document.getElementById(id)?.addEventListener('change', () => triggerLivePrediction());
  });
}

function initLivePrediction() {
  triggerLivePrediction();
}

async function triggerLivePrediction() {
  const battingTeam = document.getElementById('live-batting-team')?.value || "Chennai Super Kings";
  const bowlingTeam = document.getElementById('live-bowling-team')?.value || "Mumbai Indians";
  const venue = document.getElementById('live-venue')?.value || "Wankhede Stadium, Mumbai";
  const innings = document.getElementById('btn-inn-2')?.classList.contains('active') ? 2 : 1;
  const overs = parseFloat(document.getElementById('slider-overs')?.value || 10.0);
  const currentScore = parseInt(document.getElementById('slider-score')?.value || 85);
  const wickets = parseInt(document.getElementById('slider-wickets')?.value || 2);
  const runsLast5 = parseInt(document.getElementById('slider-runs-last5')?.value || 42);
  const wicketsLast5 = parseInt(document.getElementById('slider-wickets-last5')?.value || 1);
  const target = innings === 2 ? parseInt(document.getElementById('slider-target')?.value || 185) : 0;
  const pitchCondition = document.getElementById('live-pitch')?.value || "Normal";

  try {
    const res = await fetch(`${API_BASE}/api/predict/live`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        batting_team: battingTeam,
        bowling_team: bowlingTeam,
        venue: venue,
        innings: innings,
        overs: overs,
        current_score: currentScore,
        wickets: wickets,
        runs_last_5: runsLast5,
        wickets_last_5: wicketsLast5,
        target: target,
        pitch_condition: pitchCondition
      })
    });

    const data = await res.json();
    if (data.success) {
      updateLivePredictorUI(data);
    }
  } catch (err) {
    console.error('Error fetching live prediction:', err);
  }
}

function updateLivePredictorUI(data) {
  const scoreData = data.score_prediction;
  const winData = data.win_probability;
  const wicketData = data.wicket_prediction;

  // 1. Hero Metrics
  document.getElementById('metric-projected-score').textContent = scoreData.projected_score;
  document.getElementById('metric-score-range').textContent = `Range: ${scoreData.score_range_min} - ${scoreData.score_range_max}`;
  document.getElementById('metric-crr').textContent = scoreData.current_run_rate.toFixed(2);
  document.getElementById('metric-projected-rr').textContent = `Proj RR: ${scoreData.projected_final_run_rate.toFixed(2)}`;
  
  const reqRREl = document.getElementById('metric-rrr');
  if (winData.required_run_rate !== null) {
    reqRREl.textContent = winData.required_run_rate.toFixed(2);
    document.getElementById('metric-rrr-sub').textContent = `Needs ${winData.runs_needed} in ${winData.balls_remaining}b`;
  } else {
    reqRREl.textContent = "—";
    document.getElementById('metric-rrr-sub').textContent = "1st Innings in progress";
  }

  // 2. Win Probability Dual Bar
  document.getElementById('win-prob-team1-name').textContent = winData.batting_team;
  document.getElementById('win-prob-team2-name').textContent = winData.bowling_team;
  document.getElementById('win-prob-team1-pct').textContent = `${winData.batting_team_win_pct}%`;
  document.getElementById('win-prob-team2-pct').textContent = `${winData.bowling_team_win_pct}%`;

  const bar1 = document.getElementById('bar-team1');
  const bar2 = document.getElementById('bar-team2');
  if (bar1 && bar2) {
    bar1.style.width = `${winData.batting_team_win_pct}%`;
    bar2.style.width = `${winData.bowling_team_win_pct}%`;
  }

  // 3. Phase Breakdown
  document.getElementById('phase-pp-runs').textContent = `${scoreData.phase_breakdown.powerplay_overs_1_6} R`;
  document.getElementById('phase-mid-runs').textContent = `${scoreData.phase_breakdown.middle_overs_7_15} R`;
  document.getElementById('phase-death-runs').textContent = `${scoreData.phase_breakdown.death_overs_16_20} R`;

  // 4. Wicket Forecast
  document.getElementById('wicket-projected-final').textContent = `${wicketData.projected_final_wickets} Wkts`;
  document.getElementById('wicket-hazard-pct').textContent = `${wicketData.wicket_probability_next_2_overs_pct}%`;

  // 5. Render Win Probability Curve Chart
  renderWinProbabilityChart(winData.win_probability_curve, winData.batting_team, winData.bowling_team);
}

function renderWinProbabilityChart(curveData, team1, team2) {
  const ctx = document.getElementById('winProbChart');
  if (!ctx) return;

  const labels = curveData.map(c => `Ov ${c.over}`);
  const team1Probs = curveData.map(c => c.batting_team_prob);

  if (winProbChartInstance) {
    winProbChartInstance.destroy();
  }

  winProbChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels,
      datasets: [
        {
          label: `${team1} Win %`,
          data: team1Probs,
          borderColor: '#00f2fe',
          backgroundColor: 'rgba(0, 242, 254, 0.15)',
          fill: true,
          tension: 0.35,
          pointRadius: 4,
          pointBackgroundColor: '#00f2fe',
          borderWidth: 3
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 0,
          max: 100,
          grid: { color: 'rgba(255, 255, 255, 0.06)' },
          ticks: {
            color: '#94a3b8',
            callback: v => `${v}%`
          }
        },
        x: {
          grid: { color: 'rgba(255, 255, 255, 0.04)' },
          ticks: { color: '#94a3b8' }
        }
      },
      plugins: {
        legend: {
          labels: { color: '#f8fafc', font: { family: 'Outfit', weight: 600 } }
        },
        tooltip: {
          backgroundColor: '#0c1222',
          titleColor: '#00f2fe',
          bodyColor: '#f8fafc',
          borderColor: 'rgba(0, 242, 254, 0.4)',
          borderWidth: 1,
          callbacks: {
            label: ctx => ` ${team1}: ${ctx.raw}% | ${team2}: ${(100 - ctx.raw).toFixed(1)}%`
          }
        }
      }
    }
  });
}

/* ==========================================================================
   PRE-MATCH PREDICTOR
   ========================================================================== */
window.predictPreMatch = async function() {
  const team1 = document.getElementById('pre-team-1').value;
  const team2 = document.getElementById('pre-team-2').value;
  const venue = document.getElementById('pre-venue').value;
  const tossWinner = document.getElementById('pre-toss-winner').value;
  const tossDecision = document.getElementById('pre-toss-decision').value;
  const pitch = document.getElementById('pre-pitch').value;

  try {
    const res = await fetch(`${API_BASE}/api/predict/pre-match`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        team_1: team1,
        team_2: team2,
        venue: venue,
        toss_winner: tossWinner,
        toss_decision: tossDecision,
        pitch_condition: pitch
      })
    });

    const data = await res.json();
    if (data.success) {
      document.getElementById('pre-match-results').style.display = 'block';
      document.getElementById('pre-t1-name').textContent = team1;
      document.getElementById('pre-t2-name').textContent = team2;
      document.getElementById('pre-t1-pct').textContent = `${data.win_probability[team1]}%`;
      document.getElementById('pre-t2-pct').textContent = `${data.win_probability[team2]}%`;
      
      document.getElementById('pre-bar-t1').style.width = `${data.win_probability[team1]}%`;
      document.getElementById('pre-bar-t2').style.width = `${data.win_probability[team2]}%`;
      
      document.getElementById('pre-favorite-badge').textContent = `AI Favorite: ${data.favorite}`;
      document.getElementById('pre-par-1st').textContent = `${data.venue_insights.par_1st_innings_score} Runs`;
      document.getElementById('pre-par-2nd').textContent = `${data.venue_insights.par_2nd_innings_score} Runs`;
      document.getElementById('pre-pitch-desc').textContent = data.venue_insights.pitch_type;
      document.getElementById('pre-toss-stat').textContent = `${data.venue_insights.toss_advantage_for_chase_pct}% Chasing Win Rate`;
    }
  } catch (err) {
    console.error('Error predicting pre-match:', err);
  }
};

/* ==========================================================================
   PLAYER PERFORMANCE PREDICTOR
   ========================================================================== */
window.predictPlayerPerformance = async function() {
  const playerName = document.getElementById('player-select').value;
  const oppTeam = document.getElementById('player-opp-team').value;
  const venue = document.getElementById('player-venue').value;

  try {
    const res = await fetch(`${API_BASE}/api/predict/player`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        player_name: playerName,
        opposition_team: oppTeam,
        venue: venue
      })
    });

    const data = await res.json();
    if (data.success) {
      const p = data.data;
      document.getElementById('player-profile-box').style.display = 'block';
      document.getElementById('p-name').textContent = p.player_name;
      document.getElementById('p-role-badge').textContent = `${p.role} • ${p.style}`;
      document.getElementById('p-team').textContent = p.team || "IPL Star";
      document.getElementById('p-form').textContent = `Form: ${p.recent_form}`;

      document.getElementById('p-proj-runs').textContent = p.projected_runs;
      document.getElementById('p-proj-sr').textContent = p.projected_strike_rate;
      document.getElementById('p-proj-boundaries').textContent = `${p.projected_boundaries.expected_fours} (4s) | ${p.projected_boundaries.expected_sixes} (6s)`;

      document.getElementById('p-proj-wkts').textContent = p.projected_wickets > 0 ? `${p.projected_wickets} Wkts` : "—";
      document.getElementById('p-proj-econ').textContent = p.projected_economy ? `${p.projected_economy} RPO` : "—";
      document.getElementById('p-fantasy-pts').textContent = `${p.fantasy_points_predicted} Pts`;

      // Milestones
      document.getElementById('p-prob-30').textContent = `${p.milestone_probabilities.score_30_plus}%`;
      document.getElementById('p-prob-50').textContent = `${p.milestone_probabilities.score_50_plus}%`;
      document.getElementById('p-prob-100').textContent = `${p.milestone_probabilities.score_100}%`;
      document.getElementById('p-prob-2w').textContent = `${p.milestone_probabilities.take_2_plus_wickets}%`;

      renderPlayerRadar(p);
    }
  } catch (err) {
    console.error('Error fetching player performance:', err);
  }
};

function renderPlayerRadar(p) {
  const ctx = document.getElementById('playerRadarChart');
  if (!ctx) return;

  if (playerRadarChartInstance) playerRadarChartInstance.destroy();

  const labels = ['Batting Power', 'Consistency', 'Boundary %', 'Death Impact', 'Wicket Threat', 'Economy'];
  const values = [
    Math.min(95, p.projected_strike_rate / 2.0),
    p.milestone_probabilities.score_30_plus,
    p.projected_runs * 1.5,
    p.preferred_phase?.includes('Death') ? 92 : 65,
    p.projected_wickets * 40,
    p.projected_economy ? Math.max(20, (12 - p.projected_economy) * 15) : 30
  ];

  playerRadarChartInstance = new Chart(ctx, {
    type: 'radar',
    data: {
      labels: labels,
      datasets: [{
        label: p.player_name,
        data: values,
        backgroundColor: 'rgba(255, 210, 0, 0.25)',
        borderColor: '#ffd200',
        pointBackgroundColor: '#ffd200',
        borderWidth: 2
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          min: 0,
          max: 100,
          grid: { color: 'rgba(255, 255, 255, 0.08)' },
          angleLines: { color: 'rgba(255, 255, 255, 0.08)' },
          pointLabels: { color: '#94a3b8', font: { family: 'Outfit', size: 11, weight: 600 } },
          ticks: { display: false }
        }
      },
      plugins: {
        legend: { display: false }
      }
    }
  });
}

/* ==========================================================================
   HEAD TO HEAD ARENA
   ========================================================================== */
window.analyzeHeadToHead = async function() {
  const batter = document.getElementById('h2h-batter').value;
  const bowler = document.getElementById('h2h-bowler').value;

  try {
    const res = await fetch(`${API_BASE}/api/predict/h2h`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        batter_name: batter,
        bowler_name: bowler
      })
    });

    const data = await res.json();
    if (data.success) {
      const h = data.data;
      document.getElementById('h2h-result-box').style.display = 'block';
      document.getElementById('h2h-batter-name').textContent = h.batter;
      document.getElementById('h2h-bowler-name').textContent = h.bowler;
      document.getElementById('h2h-balls').textContent = h.balls_faced;
      document.getElementById('h2h-runs').textContent = h.runs_scored;
      document.getElementById('h2h-dismissals').textContent = h.dismissals;
      document.getElementById('h2h-sr').textContent = h.strike_rate;
      document.getElementById('h2h-dots').textContent = h.dot_balls;
      document.getElementById('h2h-boundaries').textContent = `${h.fours} (4s) | ${h.sixes} (6s)`;
      document.getElementById('h2h-verdict').textContent = h.verdict;
    }
  } catch (err) {
    console.error('Error fetching H2H:', err);
  }
};

/* ==========================================================================
   MONTE CARLO SIMULATOR
   ========================================================================== */
window.runSimulation = async function() {
  const t1 = document.getElementById('sim-team-1').value;
  const t2 = document.getElementById('sim-team-2').value;
  const venue = document.getElementById('sim-venue').value;
  const tossWinner = document.getElementById('sim-toss-winner').value;
  const tossDecision = document.getElementById('sim-toss-decision').value;
  const sims = parseInt(document.getElementById('sim-count').value || 1000);

  const btn = document.getElementById('btn-run-sim');
  if (btn) {
    btn.textContent = "⏳ Running 1,000 Monte Carlo Iterations...";
    btn.disabled = true;
  }

  try {
    const res = await fetch(`${API_BASE}/api/simulate/match`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        team_1: t1,
        team_2: t2,
        venue: venue,
        toss_winner: tossWinner,
        toss_decision: tossDecision,
        num_simulations: sims
      })
    });

    const data = await res.json();
    if (data.success) {
      const s = data.data;
      document.getElementById('sim-results-card').style.display = 'block';
      document.getElementById('sim-t1-name').textContent = t1;
      document.getElementById('sim-t2-name').textContent = t2;
      document.getElementById('sim-t1-pct').textContent = `${s.win_probabilities[t1]}%`;
      document.getElementById('sim-t2-pct').textContent = `${s.win_probabilities[t2]}%`;
      document.getElementById('sim-bar-t1').style.width = `${s.win_probabilities[t1]}%`;
      document.getElementById('sim-bar-t2').style.width = `${s.win_probabilities[t2]}%`;

      document.getElementById('sim-avg-inn1').textContent = `${s.inn1_avg_score} Runs`;
      document.getElementById('sim-avg-inn2').textContent = `${s.inn2_avg_score} Runs`;
      document.getElementById('sim-match-winner').textContent = s.detailed_match_sample.margin;
      document.getElementById('sim-potm').textContent = `POTM: ${s.detailed_match_sample.player_of_the_match}`;

      // Render Score Distribution Histogram
      renderHistogram(s.score_distribution_inn1);

      // Render Over-by-Over Timeline
      renderSimulationTimeline(s.detailed_match_sample);
    }
  } catch (err) {
    console.error('Error running simulation:', err);
  } finally {
    if (btn) {
      btn.textContent = "🎲 RUN MONTE CARLO MATCH SIMULATION";
      btn.disabled = false;
    }
  }
};

function renderHistogram(dist) {
  const ctx = document.getElementById('simHistogramChart');
  if (!ctx) return;

  if (simHistogramChartInstance) simHistogramChartInstance.destroy();

  const labels = Object.keys(dist);
  const data = Object.values(dist);

  simHistogramChartInstance = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        label: 'Frequency out of 1,000 matches',
        data: data,
        backgroundColor: 'rgba(0, 242, 254, 0.4)',
        borderColor: '#00f2fe',
        borderWidth: 2,
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: { color: '#94a3b8' }
        },
        x: {
          grid: { display: false },
          ticks: { color: '#94a3b8', font: { family: 'Outfit', weight: 600 } }
        }
      },
      plugins: {
        legend: { display: false }
      }
    }
  });
}

function renderSimulationTimeline(matchSample) {
  const timelineEl = document.getElementById('sim-timeline-list');
  if (!timelineEl) return;

  timelineEl.innerHTML = '';
  const inn1 = matchSample.innings_1;

  inn1.timeline.forEach(t => {
    const div = document.createElement('div');
    div.className = 'timeline-over-item';

    let ballsHtml = t.balls.map(b => {
      let cls = '';
      if (b === '4') cls = 'four';
      else if (b === '6') cls = 'six';
      else if (b === 'W') cls = 'wicket';
      return `<span class="ball-chip ${cls}">${b}</span>`;
    }).join('');

    div.innerHTML = `
      <span class="over-pill">Over ${t.over}</span>
      <div class="balls-flex">${ballsHtml}</div>
      <span style="font-family: var(--font-mono); font-weight: 700; color: #fff;">${t.score}/${t.wickets}</span>
    `;
    timelineEl.appendChild(div);
  });
}

/* ==========================================================================
   VENUES GALLERY
   ========================================================================== */
function renderVenuesGrid() {
  const grid = document.getElementById('venues-cards-grid');
  if (!grid || !appData.venues) return;

  grid.innerHTML = '';
  Object.entries(appData.venues).forEach(([vName, v]) => {
    const card = document.createElement('div');
    card.className = 'venue-card';
    card.innerHTML = `
      <span class="venue-city">${v.city}</span>
      <h3 class="venue-name">${vName}</h3>
      <div class="venue-stats-grid">
        <div class="venue-stat-item">
          <p>Avg 1st Inn Score</p>
          <h4>${v.avg_1st_innings_score}</h4>
        </div>
        <div class="venue-stat-item">
          <p>Record Chase</p>
          <h4>${v.highest_chase}</h4>
        </div>
        <div class="venue-stat-item">
          <p>Pace vs Spin Wkts</p>
          <h4>${v.pace_wicket_pct}% / ${v.spin_wicket_pct}%</h4>
        </div>
        <div class="venue-stat-item">
          <p>Chasing Win %</p>
          <h4>${v.toss_chase_win_pct}%</h4>
        </div>
      </div>
      <p style="font-size: 12px; color: var(--text-muted); margin-top: 12px;">
        <strong style="color: var(--text-secondary);">Pitch Nature:</strong> ${v.pitch_type} • 
        <strong style="color: var(--text-secondary);">Boundaries:</strong> ${v.boundary_size}
      </p>
    `;
    grid.appendChild(card);
  });
}
