UCL Quantitative Pricing Engine

Probabilistic Match Pricing & Market Simulation

Overview

This project builds a quantitative pricing engine for UEFA Champions League matches using an interpretable Poisson model.

It estimates latent team strengths, produces fair-value probabilities, and extends them into a market-making framework with bid–ask quotes. The system is designed to mirror a simplified quant trading pipeline: modeling → pricing → execution.


Model - Match goals are modeled as independent Poisson processes:

* Home ~ Poisson(λ_home)
* Away ~ Poisson(λ_away)

λ_home = exp(α_i − β_j + home_adv)  
λ_away = exp(α_j − β_i)

* α_i: attack strength of home team 
* β_i: defensive strength of home team
* home_adv: global home advantage

Parameters are estimated via Maximum Likelihood Estimation, using gradient ascent with normalization for identifiability.

Pricing-

Match outcome probabilities are computed from the joint distribution:

* P(Home Win), P(Draw), P(Away Win)

These represent fair-value prices derived from the model.

Market-Making-

The engine generates two-sided quotes:

* Mid = model probability
* Spread widens near uncertainty (p ≈ 0.5)

Spread = base + 0.05 * (1 - abs(p - 0.5))
where base = 0.015

Outputs actionable bid–ask prices for each outcome.


Backtesting-

A strict time-based split is used:

* Train: seasons ≤ 2020–21
* Test: seasons 2021–2022

This ensures all predictions are made using only past data (no leakage), mimicking real deployment.

Performance-

* Train Log Loss: 0.8822
* Test Log Loss: 0.9973
* Baseline (random): 1.0986

→ ~9% improvement out-of-sample

EXAMPLE OUTPUT - Match: Paris Saint-Germain (Home) vs Manchester City (Away)

[MODEL PROBABILITIES]
  P(Paris Saint-Germain Win): 0.719
  P(Draw): 0.148
  P(Manchester City Win): 0.133

[MARKET QUOTE - Paris Saint-Germain WIN]
  Bid: 0.692 | Ask: 0.746

System Design

1. Model → estimate team strengths
2. Pricing → convert to probabilities
3. Market → generate bid–ask quotes
4. Execution (external) → integrated with Kelly-based bankroll simulator (IPL project)


Key Features-

* Pure Python / NumPy 
* Custom MLE optimization (numerical gradients)
* Clean separation: modelling, pricing, execution
* Handles unseen teams in test data


Limitations-

* Independent goal assumption
* No time-decay (non-stationarity not modeled)
* Simulated market prices
* Some overfitting (train vs test gap)


Next Steps-

* Analytical gradients (faster training)
* Time-decay weighting
* Dixon–Coles adjustment
* Real market odds integration
* Full Kelly-based backtesting

Key Insight-

Probability estimation alone is not enough — profitability depends on calibration, pricing, and position sizing.