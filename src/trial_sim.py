"""
trial_sim.py

Trial skeleton for Thanatos NeuroSim.
- Uses pkpd module to get receptor occupancy time-series for a compound.
- Uses a simple mapping from network-level summary statistic (e.g., peak activation)
  to clinical endpoint (e.g., symptom reduction).
- Simulates randomized parallel group trial and computes effect size and p-value.

Behavior: if network simulator (surge_propagation) available, uses it; otherwise uses a simple surrogate mapping.
"""

import numpy as np
import pandas as pd
from pkpd import get_compound_profile, occupancy_time_from_profile
import os
import math
from typing import List

# Try to import surge_propagation if available
try:
    from surge_propagation import simulate_surge, propagate_surge
    SURGE_AVAILABLE = True
except Exception:
    SURGE_AVAILABLE = False


def neural_summary_from_occupancy(occupancies: dict) -> float:
    """Simple surrogate: combine occupancies across targets into a single neural perturbation score.
    For example, weighted sum of max occupancies.
    """
    score = 0.0
    for i, (t, arr) in enumerate(occupancies.items()):
        score += np.max(arr) * (1.0 / (1 + i))
    return float(score)


def simulate_subject(compound_name: str, dose: float, times, variability=0.2):
    prof = get_compound_profile(compound_name)
    # sample PK variability on Vd and ke
    prof_local = dict(prof)
    prof_local['pk'] = dict(prof['pk'])
    prof_local['pk']['Vd'] *= np.random.lognormal(mean=0, sigma=variability)
    prof_local['pk']['ke'] *= np.random.lognormal(mean=0, sigma=variability)

    occ = occupancy_time_from_profile(prof_local, dose, times)
    # produce neural summary
    summary = neural_summary_from_occupancy(occ)
    # add subject noise
    summary += np.random.normal(0, 0.05)
    return summary

def run_trial(compound_name: str, dose: float, n_per_arm: int = 50, seed: int = 42):
    np.random.seed(seed)
    times = np.linspace(0, 24, 49)
    # Simulate control (placebo) as baseline low neural perturbation
    ctrl = [simulate_subject('placebo', 0.0, times) for _ in range(n_per_arm)]
    treat = [simulate_subject(compound_name, dose, times) for _ in range(n_per_arm)]

    ctrl = np.array(ctrl)
    treat = np.array(treat)

    # Map neural summary to clinical change (e.g., depression score reduction): assume linear mapping
    # clinical_change = alpha * neural_summary + noise
    alpha = 10.0  # scale factor: 1 unit neural -> 10 points on scale (example)
    ctrl_clin = alpha * ctrl + np.random.normal(0, 1.0, size=ctrl.shape)
    treat_clin = alpha * treat + np.random.normal(0, 1.0, size=treat.shape)

    # compute effect size
    mean_diff = treat_clin.mean() - ctrl_clin.mean()
    pooled_sd = math.sqrt((treat_clin.var(ddof=1) + ctrl_clin.var(ddof=1)) / 2.0)
    cohen_d = mean_diff / (pooled_sd + 1e-9)

    # simple t-test
    from scipy.stats import ttest_ind
    tstat, pval = ttest_ind(treat_clin, ctrl_clin, equal_var=False)

    results = {
        'n_per_arm': n_per_arm,
        'mean_ctrl': float(ctrl_clin.mean()),
        'mean_treat': float(treat_clin.mean()),
        'mean_diff': float(mean_diff),
        'cohen_d': float(cohen_d),
        'tstat': float(tstat),
        'pval': float(pval)
    }
    return results


if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    for comp, dose in [('psilocin', 10.0), ('ketamine', 50.0)]:
        print('Running trial simulation for', comp)
        res = run_trial(comp, dose, n_per_arm=50)
        print(res)