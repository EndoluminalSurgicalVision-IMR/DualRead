"""GRPO group-normalized advantages.

Per prompt i over its G rollouts:
    mu_i    = mean_g R_ig
    sigma_i = sqrt( mean_g (R_ig - mu_i)^2 )
    A_ig    = 0                         if sigma_i < delta
              (R_ig - mu_i)/(sigma_i+delta)  otherwise
and the SAME A_ig is applied to every token of completion o_ig.

Everything feeding the reward (a, c, z, eligibility, Omega, partner rollouts) is
stop-gradient; partner rollouts are sampled reward context only (Alg. 3 line 156).
"""

from __future__ import annotations

import numpy as np

DEFAULT_DELTA = 1e-6


def group_normalize(rewards, delta: float = DEFAULT_DELTA):
    """Return advantages with the same shape as ``rewards`` ([n_prompt][G])."""
    out = []
    for row in rewards:
        r = np.asarray(row, dtype=np.float64)
        mu = r.mean()
        sigma = np.sqrt(np.mean((r - mu) ** 2))
        if sigma < delta:
            out.append([0.0] * len(row))
        else:
            out.append(((r - mu) / (sigma + delta)).tolist())
    return out


def group_std(rewards):
    """Per-prompt advantage-input std (logged as an audit signal)."""
    return [float(np.std(np.asarray(row, dtype=np.float64))) for row in rewards]
