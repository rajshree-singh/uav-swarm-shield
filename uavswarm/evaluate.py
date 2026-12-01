"""Common evaluation loop: any controller that maps (env, obs) -> actions."""
import numpy as np
from .env import UAVSwarmEnv


def evaluate(make_cfg, controller, episodes=100, seed0=50_000, H_window=1.0):
    """controller(env, obs) -> actions dict. Returns list of per-episode metric dicts."""
    rows = []
    for ep in range(episodes):
        env = UAVSwarmEnv(make_cfg())
        obs = env.reset(seed=seed0 + ep)
        if hasattr(controller, "reset"):
            controller.reset(env)
        acc = {k: 0.0 for k in ["A", "EG", "TP", "J", "SR", "DR", "E"]}
        su = 0.0
        rests, dips, rest_steps, dip_steps = 0, 0, [], []
        first = None
        done = False
        steps = 0
        while not done:
            acts = controller(env, obs)
            obs, _, cost, done, info = env.step(acts)
            steps += 1
            m = info["metrics"]
            for k in acc:
                acc[k] += m[k]
            ua = env.u_bar[env.mode == 0]
            su += float(ua.std()) if len(ua) else 0.0
            rests += len(info["rests"])
            rest_steps += [env.t] * len(info["rests"])
            if cost > 0:
                dip_steps.append(env.t)
                if first is None:
                    first = env.t * env.cfg.dt
        win = int(round(H_window / env.cfg.dt))
        row = {k: v / steps for k, v in acc.items()}
        row.update(sigma_u=su / steps, rests=rests,
                   rest_windows_with_dip=sum(any(r < d <= r + win for d in dip_steps) for r in rest_steps),
                   violation_rate=len(dip_steps) / steps,
                   TTF_h=first if first is not None else steps * env.cfg.dt, episode=ep)
        rows.append(row)
    return rows


def summarize(rows, keys=("A", "EG", "TP", "J", "SR", "DR", "sigma_u", "rests", "rest_windows_with_dip", "violation_rate")):
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]) / np.sqrt(len(rows)))) for k in keys}
