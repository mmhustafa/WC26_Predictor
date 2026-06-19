# FIFA World Cup 2026 Winner Prediction

A machine learning system that predicts the winner of the 2026 FIFA World Cup by training XGBoost models on historical international match data and running a full Monte Carlo tournament simulation 10,000 times across the complete 104-match bracket.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Data Sources](#data-sources)
- [Pipeline](#pipeline)
- [Feature Engineering](#feature-engineering)
- [Model Training](#model-training)
- [Tournament Simulation](#tournament-simulation)
- [Results](#results)

---

## Project Overview

The project simulates the entire FIFA World Cup 2026 — from the group stage through to the final — using a data-driven approach. Each match outcome is determined by two XGBoost models predicting home and away goals separately, with Poisson sampling applied to generate stochastic scores. Running 10,000 full simulations produces stable win probability estimates for all 48 participating nations.

---

## Repository Structure

```
project/
├── predict_wc26.ipynb          # Main notebook (end-to-end pipeline)
├── Data/
│   ├── results.csv             # Historical international match results
│   ├── shootouts.csv           # Historical penalty shootout outcomes
│   ├── eloratings.csv          # Historical Elo ratings (all nations)
│   ├── elo_ratings_wc2026.csv  # Current Elo ratings for WC26 participants
│   └── wc26_groups.csv         # Official WC26 group assignments (48 teams)
├── training_data.csv           # Generated: engineered training dataset
├── wc26_features.csv           # Generated: per-team feature snapshot
├── model_home.pkl              # Saved XGBoost model (home goals)
├── model_away.pkl              # Saved XGBoost model (away goals)
└── monte_carlo_results.csv     # Generated: win probabilities from 10,000 simulations
```

---

## Data Sources

| File | Description |
|---|---|
| `results.csv` | Match-by-match historical results including date, teams, scores, tournament, and venue |
| `shootouts.csv` | Records of matches decided by penalty shootout |
| `eloratings.csv` | Time-series Elo ratings for national teams |
| `elo_ratings_wc2026.csv` | Current Elo snapshot for the 48 WC26 participants |
| `wc26_groups.csv` | Official group allocations (Groups A through L) for the 48-team format |

---

## Pipeline

The notebook runs five sequential stages:

1. **Data Loading and Cleaning** — Load all datasets, standardise team names, fix date format inconsistencies, and filter training data to matches from 2000 onwards.
2. **Feature Engineering** — Build Elo-based strength features, rolling form statistics, and head-to-head records for every historical match.
3. **WC26 Feature Snapshot** — Apply the same feature logic to all 48 World Cup participants using their current ratings and most recent form.
4. **Model Training** — Train two XGBoost models on a time-based split, evaluate performance, and save both models.
5. **Tournament Simulation** — Simulate the full bracket once (verbose), then repeat 10,000 times silently to produce win probabilities.

---

## Feature Engineering

Each match is represented by 25 features across four categories:

**Elo Strength** — Each team's Elo rating for the match year, plus the difference and ratio between them. Historical ratings are forward-filled to avoid gaps, and the current WC26 Elo snapshot is used for simulation.

**Rolling Form** — Goals scored, goals conceded, points earned, and win rate — calculated over both the last 5 and last 10 matches for each team. A one-period shift is applied before each rolling window to prevent data leakage.

**Head-to-Head** — From the last 10 prior meetings between the two teams: number of matches played, the home team's historical win rate, and average goal difference. A neutral prior (0.5 win rate, 0.0 goal difference) is used when no prior history exists.

**Match Context** — A neutral venue flag and a tournament weight. Weights range from 1.00 for FIFA World Cup matches down to 0.40 for friendlies, reflecting the varying stakes and squad intensity across competitions.

---

## Model Training

Two XGBoost regressors are trained independently — one for home goals and one for away goals — using a Poisson objective, which is well suited to count data like football scores. The dataset is split chronologically: all matches before 2022 are used for training, and matches from 2022 onwards form the test set. Both models are evaluated against a naive baseline that always predicts the mean goal count, with performance reported as Mean Absolute Error and improvement percentage over that baseline. Feature importance charts are generated for both models. The trained models are serialised to disk and loaded for all subsequent simulations.

---

## Tournament Simulation

**Match simulation** — For each match, expected goals (`xG`) are predicted by both models and used as the rate parameter for independent Poisson draws. Knockout matches replay until a winner is found.

**Group stage** — All 12 groups (4 teams each) are simulated as a round-robin. The top two finishers in each group qualify directly. The best 8 third-place teams across all groups also advance, bringing the total to 32 qualified teams.

**Third-place slot assignment** — FIFA's bracket specifies which third-place slots accept teams from which groups. A backtracking algorithm resolves this constraint, assigning the 8 qualified third-place teams to their correct bracket positions.

**Knockout bracket** — Five rounds following the official FIFA WC26 structure:

| Round | Matches |
|---|---|
| Round of 32 | M73 – M88 |
| Round of 16 | M89 – M96 |
| Quarter-finals | M97 – M100 |
| Semi-finals | M101 – M102 |
| Third-place playoff | M103 |
| Final | M104 |

---

## Results

After 10,000 Monte Carlo simulations, the win probability table is as follows:

| Rank | Team | Wins | Win % |
|---|---|---|---|
| 1 | Spain | 2304 | 23.04% |
| 2 | Argentina | 2093 | 20.93% |
| 3 | France | 1318 | 13.18% |
| 4 | England | 720 | 7.20% |
| 5 | Portugal | 529 | 5.29% |
| 6 | Brazil | 482 | 4.82% |
| 7 | Netherlands | 385 | 3.85% |
| 8 | Colombia | 370 | 3.70% |
| 9 | Germany | 232 | 2.32% |
| 10 | Ecuador | 210 | 2.10% |
| 11 | Belgium | 197 | 1.97% |
| 12 | Croatia | 176 | 1.76% |
| 13 | Turkey | 141 | 1.41% |
| 14 | Switzerland | 133 | 1.33% |
| 15 | Japan | 115 | 1.15% |
| 16 | Norway | 109 | 1.09% |
| 17 | Mexico | 105 | 1.05% |
| 18 | Senegal | 95 | 0.95% |
| 19 | Uruguay | 88 | 0.88% |
| 20 | Austria | 48 | 0.48% |
| 21 | Morocco | 42 | 0.42% |
| 22 | Paraguay | 23 | 0.23% |
| 23 | Canada | 23 | 0.23% |
| 24 | Iran | 13 | 0.13% |
| 25 | Australia | 9 | 0.09% |
| 26 | South Korea | 7 | 0.07% |
| 27 | Czechia | 7 | 0.07% |
| 28 | Algeria | 6 | 0.06% |
| 29 | Uzbekistan | 4 | 0.04% |
| 30 | United States | 3 | 0.03% |
| 31 | Scotland | 3 | 0.03% |
| 32 | Panama | 3 | 0.03% |
| 33 | Egypt | 3 | 0.03% |
| 34 | DR Congo | 1 | 0.01% |
| 35 | Tunisia | 1 | 0.01% |
| 36 | Bosnia and Herzegovina | 1 | 0.01% |
| 37 | Ivory Coast | 1 | 0.01% |

Spain and Argentina emerge as the two dominant contenders, together accounting for over 44% of all simulated titles. France is the only other team with a double-digit win probability. The remaining 11 teams with non-zero probabilities hold realistic but slim chances, consistent with the depth of competition at a 48-team tournament.

---
> **Note:** The notebook (`predict_wc26.ipynb`) contains the full implementation with inline comments, intermediate outputs, and printed examples at each stage — including a verbose single-tournament simulation that prints group tables, qualified teams, and every knockout round result before the Monte Carlo run begins.
