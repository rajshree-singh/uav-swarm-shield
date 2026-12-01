"""Observation features for the learner (local, decentralized) and global features (critics, P2 baseline)."""
import numpy as np
from .env import A, D, S, W, F, R
from .shield import rest_bound

N_MODES = 6


def _onehot(i, k):
    v = np.zeros(k, dtype=np.float32)
    v[i] = 1.0
    return v


def own_dim(cfg):
    return len(cfg.types) + N_MODES + 11


def nb_dim(cfg):
    return len(cfg.types) + N_MODES + 3


def rest_check(env, obs_i, eps, H):
    """Shield as an action mask (pre-shielding): may UAV i rest right now? Returns (ok, U)."""
    if obs_i["mode"] != A or not obs_i["holds_token"] or obs_i["time_since_last_rest"] < H:
        return False, 1.0
    U, _ = rest_bound(env, obs_i, H)
    return U <= eps, U


def agent_features(env, obs, eps, H):
    """Returns own [n, d_own], neighbours [n, deg, d_nb], nb_mask [n, deg], mode_mask [n, 3], rest_ok [n]."""
    c = env.cfg
    n, T = c.n, len(c.types)
    deg = max(len(nb) for nb in env.neigh)
    own = np.zeros((n, own_dim(c)), np.float32)
    nbf = np.zeros((n, deg, nb_dim(c)), np.float32)
    nbm = np.zeros((n, deg), np.float32)
    mmask = np.zeros((n, 3), np.float32)          # 0 rest, 1 stay, 2 wake
    rest_ok = np.zeros(n, bool)
    for i in range(n):
        o = obs[i]
        ok, U = rest_check(env, o, eps, H)
        rest_ok[i] = ok
        s_view = (o["mode"] == A) + sum(p[0] == A for p, _ in o["neighbours"].values())
        own[i] = np.concatenate([
            _onehot(o["type"], T), _onehot(o["mode"], N_MODES),
            [o["e"], o["u_bar"], min(o["w"] / env.C[i], 2.0), o["W_tot"] / c.W_max,
             float(o["holds_token"]), min(o["time_since_last_rest"] / max(H, 1e-6), 1.0),
             s_view / n, (s_view - c.k) / n, float(ok), min(U, 1.0), o["t"] / c.horizon_steps]])
        for slot, (j, (p, age)) in enumerate(sorted(o["neighbours"].items())):
            nbf[i, slot] = np.concatenate([_onehot(p[3], T), _onehot(p[0], N_MODES),
                                           [p[1], p[2], min(age * c.dt / max(H, 1e-6), 1.0)]])
            nbm[i, slot] = 1.0
        mmask[i, 1] = 1.0
        if o["mode"] == A and ok:
            mmask[i, 0] = 1.0
        if o["mode"] == S:
            mmask[i, 2] = 1.0
    return own, nbf, nbm, mmask, rest_ok


def global_features(env):
    """Swarm-level summary (true state). Used by the central critics and by the Paper 2 controller."""
    c, m = env.cfg, env.mode
    act = m == A
    u = env.u_bar[act]
    e = env.e
    return np.array([
        act.mean(), (m == D).mean(), ((m == S) | (m == W)).mean(), ((m == F) | (m == R)).mean(),
        (act.sum() - c.k) / c.n, env.W_tot / c.W_max,
        e[act].mean() if act.any() else 0.0, e[act].min() if act.any() else 0.0, e.mean(),
        u.mean() if len(u) else 0.0, u.std() if len(u) else 0.0,
        env.t / c.horizon_steps, float(env.s() >= c.k)], dtype=np.float32)


GLOBAL_DIM = 13
