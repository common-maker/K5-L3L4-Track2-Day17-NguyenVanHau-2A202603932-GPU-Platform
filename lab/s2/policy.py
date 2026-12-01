"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue- and arrival-rate-aware autoscaler with cold-start dampening."""
    prev_t = mem.get("prev_t")
    prev_w = mem.get("prev_w", 0)
    dt = max(1.0, obs.t - prev_t) if prev_t is not None else float(DECIDE_EVERY)

    # Estimate arrival rate (tasks/s): when queue grows/shrinks, net delta + served approximates arrivals.
    if prev_t is None:
        rate_inst = float(obs.running)
    elif obs.waiting > 0 or prev_w > 0:
        rate_inst = max(0.0, float(obs.running) + (obs.waiting - prev_w) / dt)
    else:
        rate_inst = float(obs.running)

    ema = mem.get("lam_ema")
    lam = rate_inst if ema is None else (0.6 * rate_inst + 0.4 * ema)
    mem["prev_t"] = obs.t
    mem["prev_w"] = obs.waiting
    mem["lam_ema"] = lam

    # Steady-state workers for estimated arrival rate + drain workers for queued backlog.
    # Drain horizon scales mildly with cold_s so short bursts do not over-spawn slow cold-start workers.
    drain_horizon = max(float(DECIDE_EVERY), 0.5 * obs.cold_s)
    steady_workers = lam / (obs.capacity * 0.85)
    drain_workers = obs.waiting / (obs.capacity * drain_horizon)
    raw_desired = math.ceil(steady_workers + drain_workers)
    raw_desired = max(MIN_WORKERS, min(MAX_WORKERS, raw_desired))

    # Avoid scaling down too eagerly when workers are still cold-starting or load just dipped.
    cooldown = max(20.0, min(45.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= cooldown]

    current = obs.ready + obs.starting
    if raw_desired < current:
        # Only scale down if queue is empty and sustained recommendation across window is lower.
        if obs.waiting > 0:
            return current
        return max(d for _, d in hist)
    return raw_desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
