"""Baseline (non-learning) policies. Each maps the observation dict to an action dict.

Action per UAV: (z, eta, phi), z in {-1 rest, 0 stay, +1 wake}.
"""
import numpy as np
from .env import A, D, S


def _believed_counts(o):
    modes = [p[0] for p, _ in o["neighbours"].values()] + [o["mode"]]
    return sum(m == A for m in modes), sum(m == D for m in modes)


class AllActive:
    """Never rest; wake every standby UAV. Energy baseline (EG reference)."""
    def __call__(self, obs):
        return {i: (+1 if o["mode"] == S else 0, 1.0, 0.0) for i, o in obs.items()}


class P1Rule:
    """Paper 1's fixed rule: one deactivation at a time while s > k; standby UAVs always wake.
    The resting UAV is the lowest-id active one, so all UAVs agree without a scheduler."""
    def __init__(self, k):
        self.k = k

    def __call__(self, obs):
        acts = {}
        for i, o in obs.items():
            z = 0
            if o["mode"] == S:
                z = +1
            elif o["mode"] == A:
                s_hat, d_hat = _believed_counts(o)
                lower_active = [j for j, (p, _) in o["neighbours"].items() if p[0] == A and j < i]
                if d_hat == 0 and not lower_active and s_hat > self.k:
                    z = -1
            acts[i] = (z, 1.0, 0.0)
        return acts


class GreedyRest:
    """Rests whenever it believes s > k (every active UAV asks); wakes only when s <= k.
    Saves the most energy without a shield; used to show what the shield prevents."""
    def __init__(self, k, wake_margin=0):
        self.k, self.wake_margin = k, wake_margin

    def __call__(self, obs):
        acts = {}
        for i, o in obs.items():
            s_hat, _ = _believed_counts(o)
            z = 0
            if o["mode"] == A and s_hat > self.k:
                z = -1
            elif o["mode"] == S and s_hat <= self.k + self.wake_margin:
                z = +1
            acts[i] = (z, 1.0, 0.0)
        return acts


class RandomPolicy:
    def __init__(self, p_rest=0.02, p_wake=0.05, seed=0):
        self.p_rest, self.p_wake = p_rest, p_wake
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        acts = {}
        for i, o in obs.items():
            z = 0
            if o["mode"] == A and self.rng.random() < self.p_rest:
                z = -1
            elif o["mode"] == S and self.rng.random() < self.p_wake:
                z = +1
            acts[i] = (z, float(self.rng.uniform(0.8, 1.0)), float(self.rng.normal()))
        return acts
