"""Exact rational model of dialogue forgetting for robot-use agents.

Inspired by "When Should Robot-Use Agents Forget?" (arXiv:2612.41181).
Only the abstract was read; this module formalises its core observation at
the smallest scale that keeps the mechanism: after a grasp, the physical
state either *holds* (dialogue history still matches reality, so retaining
it helps) or *slips* (history is stale, so retaining it hurts).  Clearing
the dialogue trades a loss on holds for a gain after slips, and a balanced
mix can mask both effects.  Anchor Preemption instead watches frozen vision
mid-move and clears only when the signal says the grasp slipped.

Everything is computed exactly with ``fractions.Fraction``; no Monte-Carlo.

Model
-----
An episode needs ``need`` units of progress within ``budget`` steps.
Each step succeeds (one unit) with a probability that depends on the true
state (hold/slip) and the dialogue mode (retained/cleared):

- ``p_hold_retain``  -- plan in dialogue is valid: fastest.
- ``p_hold_clear``   -- replanning from fresh views: slower.
- ``p_slip_retain``  -- following a stale plan: slowest.
- ``p_slip_clear``   -- recovery from fresh views.

Policies: ``retain``, ``clear``, ``delay(d)`` (retain d steps, then clear),
``anchor`` (each retained step first checks a frozen-vision signal; on an
alarm it halts ``halt`` steps and clears), ``biased_check`` (same but the
retained dialogue biases the check toward "holding", scaling sensitivity
down), and ``oracle`` (knows the true state).  A dynamic variant lets a
hold slip mid-task with a per-step hazard.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

F = Fraction


@dataclass(frozen=True)
class Params:
    p_hold_retain: Fraction = F(3, 4)
    p_hold_clear: Fraction = F(1, 2)
    p_slip_retain: Fraction = F(1, 8)
    p_slip_clear: Fraction = F(1, 2)
    need: int = 4
    budget: int = 8

    def prob(self, state: str, mode: str) -> Fraction:
        return {
            ("hold", "retain"): self.p_hold_retain,
            ("hold", "clear"): self.p_hold_clear,
            ("slip", "retain"): self.p_slip_retain,
            ("slip", "clear"): self.p_slip_clear,
        }[(state, mode)]


DEFAULT = Params()


def _fixed_mode_success(params: Params, state: str, mode: str,
                        budget: int, need: int) -> Fraction:
    """P(need successes in budget steps) at constant per-step probability."""
    p = params.prob(state, mode)
    # DP over steps left / progress still needed.
    dp = [F(0)] * (need + 1)
    dp[0] = F(1)
    for _ in range(budget):
        ndp = [F(1)] + [F(0)] * need
        for k in range(1, need + 1):
            ndp[k] = p * dp[k - 1] + (1 - p) * dp[k]
        dp = ndp
    return dp[need]


def _delayed_success(params: Params, state: str, delay: int) -> Fraction:
    """Retain for ``delay`` steps, then clear for the rest of the budget."""
    delay = min(delay, params.budget)
    p_r = params.prob(state, "retain")
    # Distribution of progress after the retained phase.
    dist = [F(1)] + [F(0)] * params.need
    for _ in range(delay):
        nd = [F(0)] * (params.need + 1)
        for k in range(params.need + 1):
            if dist[k] == 0:
                continue
            nd[k] += dist[k] * (1 - p_r)
            nd[min(k + 1, params.need)] += dist[k] * p_r
        dist = nd
    total = F(0)
    for k in range(params.need + 1):
        if dist[k] == 0:
            continue
        total += dist[k] * _fixed_mode_success(
            params, state, "clear", params.budget - delay, params.need - k)
    return total


def _anchor_success(params: Params, state: str, sens: Fraction,
                    fp: Fraction, halt: int) -> Fraction:
    """Frozen-vision check before each retained step; alarm -> halt + clear."""
    alarm = sens if state == "slip" else fp
    p_r = params.prob(state, "retain")

    @lru_cache(maxsize=None)
    def go(steps_left: int, need: int) -> Fraction:
        if need <= 0:
            return F(1)
        if steps_left <= 0:
            return F(0)
        # Alarm: burn `halt` steps halting, then continue cleared.
        cleared = _fixed_mode_success(
            params, state, "clear", max(steps_left - halt, 0), need)
        # No alarm: one retained step.
        step = p_r * go(steps_left - 1, need - 1) + \
            (1 - p_r) * go(steps_left - 1, need)
        return alarm * cleared + (1 - alarm) * step

    return go(params.budget, params.need)


def success(params: Params, policy: str, state: str, *,
            delay: int = 0, sens: Fraction = F(3, 4), fp: Fraction = F(1, 8),
            halt: int = 1, bias: Fraction = F(1, 2)) -> Fraction:
    """Exact success probability of ``policy`` in a fixed true ``state``."""
    if policy == "retain":
        return _fixed_mode_success(params, state, "retain",
                                   params.budget, params.need)
    if policy == "clear":
        return _fixed_mode_success(params, state, "clear",
                                   params.budget, params.need)
    if policy == "delay":
        return _delayed_success(params, state, delay)
    if policy == "anchor":
        return _anchor_success(params, state, sens, fp, halt)
    if policy == "biased_check":
        # Retained dialogue biases the visual check toward "holding":
        # effective sensitivity is scaled by (1 - bias).
        return _anchor_success(params, state, sens * (1 - bias), fp, halt)
    if policy == "oracle":
        return success(params, "retain" if state == "hold" else "clear",
                       state)
    raise ValueError(policy)


def mixed(params: Params, policy: str, p_slip: Fraction, **kw) -> Fraction:
    """Success averaged over a mix with slip share ``p_slip``."""
    return (1 - p_slip) * success(params, policy, "hold", **kw) + \
        p_slip * success(params, policy, "slip", **kw)


def masking(params: Params = DEFAULT) -> dict:
    """Decompose clearing's effect: gain after slip, loss on hold, net."""
    gain = success(params, "clear", "slip") - success(params, "retain", "slip")
    loss = success(params, "retain", "hold") - success(params, "clear", "hold")
    return {
        "gain_slip": gain,
        "loss_hold": loss,
        "net_balanced": (gain - loss) / 2,
        # Break-even slip share: net(p) = p*gain - (1-p)*loss = 0.
        "breakeven_p": loss / (gain + loss) if gain + loss else None,
    }


def expected_steps(params: Params, policy: str, state: str, *,
                   delay: int = 0, sens: Fraction = F(3, 4),
                   fp: Fraction = F(1, 8), halt: int = 1) -> Fraction:
    """Expected steps consumed until success or budget exhaustion."""
    if policy in ("retain", "clear"):
        p = params.prob(state, policy)

        @lru_cache(maxsize=None)
        def go_fixed(steps_left: int, need: int) -> Fraction:
            if need <= 0 or steps_left <= 0:
                return F(0)
            return 1 + p * go_fixed(steps_left - 1, need - 1) + \
                (1 - p) * go_fixed(steps_left - 1, need)

        return go_fixed(params.budget, params.need)
    if policy == "delay":
        # Retained phase with a countdown, then cleared phase.
        p_r = params.prob(state, "retain")
        p_c = params.prob(state, "clear")

        @lru_cache(maxsize=None)
        def go_delay(steps_left: int, need: int, delay_left: int) -> Fraction:
            if need <= 0 or steps_left <= 0:
                return F(0)
            p = p_r if delay_left > 0 else p_c
            nd = max(delay_left - 1, 0)
            return 1 + p * go_delay(steps_left - 1, need - 1, nd) + \
                (1 - p) * go_delay(steps_left - 1, need, nd)

        return go_delay(params.budget, params.need, delay)
    if policy == "anchor":
        alarm = sens if state == "slip" else fp
        p_r = params.prob(state, "retain")
        p_c = params.prob(state, "clear")

        @lru_cache(maxsize=None)
        def go_cleared(steps_left: int, need: int) -> Fraction:
            if need <= 0 or steps_left <= 0:
                return F(0)
            return 1 + p_c * go_cleared(steps_left - 1, need - 1) + \
                (1 - p_c) * go_cleared(steps_left - 1, need)

        @lru_cache(maxsize=None)
        def go_anchor(steps_left: int, need: int) -> Fraction:
            if need <= 0 or steps_left <= 0:
                return F(0)
            halted = min(halt, steps_left)
            after_alarm = halted + go_cleared(steps_left - halted, need)
            step = 1 + p_r * go_anchor(steps_left - 1, need - 1) + \
                (1 - p_r) * go_anchor(steps_left - 1, need)
            return alarm * after_alarm + (1 - alarm) * step

        return go_anchor(params.budget, params.need)
    if policy == "oracle":
        return expected_steps(
            params, "retain" if state == "hold" else "clear", state)
    raise ValueError(policy)


def dynamic_success(params: Params, policy: str, hazard: Fraction, *,
                    sens: Fraction = F(3, 4), fp: Fraction = F(1, 8),
                    halt: int = 1) -> Fraction:
    """Episode starts holding; each step a hold may slip with ``hazard``.

    The slip (if any) happens before the step's action.  ``anchor`` checks
    frozen vision before acting while dialogue is retained; once cleared it
    stays cleared.  ``oracle`` clears the instant a slip occurs.
    """

    @lru_cache(maxsize=None)
    def go(steps_left: int, need: int, state: str, mode: str) -> Fraction:
        if need <= 0:
            return F(1)
        if steps_left <= 0:
            return F(0)
        if policy == "oracle":
            mode = "retain" if state == "hold" else "clear"
        if policy == "anchor" and mode == "retain":
            alarm = sens if state == "slip" else fp
            cleared = go(max(steps_left - halt, 0), need, state, "clear")
            step = _act(steps_left, need, state, mode)
            return alarm * cleared + (1 - alarm) * step
        return _act(steps_left, need, state, mode)

    def _act(steps_left: int, need: int, state: str, mode: str) -> Fraction:
        p = params.prob(state, mode)
        total = F(0)
        for prob, got in ((p, 1), (1 - p, 0)):
            if prob == 0:
                continue
            if state == "hold" and hazard:
                total += prob * (
                    (1 - hazard) * go(steps_left - 1, need - got,
                                      "hold", mode)
                    + hazard * go(steps_left - 1, need - got,
                                  "slip", mode))
            else:
                total += prob * go(steps_left - 1, need - got, state, mode)
        return total

    start_mode = "clear" if policy == "clear" else "retain"
    return go(params.budget, params.need, "hold", start_mode)


def census() -> dict:
    """Grid census: how often conditional effects mask each other overall."""
    counts = {"cells": 0, "clear_wins_mix": 0, "retain_wins_mix": 0,
              "masking": 0, "anchor_beats_both": 0, "anchor_beats_clear": 0,
              "oracle_gap_anchor": F(0)}
    for p_hr in (F(5, 8), F(3, 4), F(7, 8)):
        for p_sr in (F(0), F(1, 8), F(1, 4)):
            for p_sc in (F(3, 8), F(1, 2), F(5, 8)):
                for budget in (6, 8, 10):
                    prm = Params(p_hold_retain=p_hr, p_slip_retain=p_sr,
                                 p_slip_clear=p_sc, budget=budget)
                    counts["cells"] += 1
                    gain = success(prm, "clear", "slip") - \
                        success(prm, "retain", "slip")
                    loss = success(prm, "retain", "hold") - \
                        success(prm, "clear", "hold")
                    net = (gain - loss) / 2
                    if net > 0:
                        counts["clear_wins_mix"] += 1
                    elif net < 0:
                        counts["retain_wins_mix"] += 1
                    # Masking: both conditional effects large, net small.
                    if gain > F(1, 5) and loss > F(1, 5) and \
                            abs(net) < min(gain, loss) / 4:
                        counts["masking"] += 1
                    anchor = mixed(prm, "anchor", F(1, 2))
                    if anchor > mixed(prm, "retain", F(1, 2)) and \
                            anchor > mixed(prm, "clear", F(1, 2)):
                        counts["anchor_beats_both"] += 1
                    if anchor > mixed(prm, "clear", F(1, 2)):
                        counts["anchor_beats_clear"] += 1
                    counts["oracle_gap_anchor"] += \
                        mixed(prm, "oracle", F(1, 2)) - anchor
    counts["oracle_gap_anchor"] /= counts["cells"]
    return counts
