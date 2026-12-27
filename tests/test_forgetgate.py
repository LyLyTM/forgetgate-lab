import unittest
from fractions import Fraction as F

from forgetgate.core import (DEFAULT, Params, census, dynamic_success,
                             expected_steps, masking, mixed, success)


class TestConditionalEffects(unittest.TestCase):
    def test_retain_wins_on_hold_clear_wins_on_slip(self):
        self.assertGreater(success(DEFAULT, "retain", "hold"),
                           success(DEFAULT, "clear", "hold"))
        self.assertGreater(success(DEFAULT, "clear", "slip"),
                           success(DEFAULT, "retain", "slip"))

    def test_clear_is_state_independent_by_construction(self):
        # p_hold_clear == p_slip_clear in the default parameters.
        self.assertEqual(success(DEFAULT, "clear", "hold"),
                         success(DEFAULT, "clear", "slip"))

    def test_oracle_dominates_every_policy_both_states(self):
        for state in ("hold", "slip"):
            for pol in ("retain", "clear", "anchor", "biased_check"):
                self.assertGreaterEqual(success(DEFAULT, "oracle", state),
                                        success(DEFAULT, pol, state))

    def test_masking_identity_and_breakeven(self):
        m = masking()
        self.assertEqual(m["net_balanced"],
                         (m["gain_slip"] - m["loss_hold"]) / 2)
        p = m["breakeven_p"]
        self.assertEqual(mixed(DEFAULT, "clear", p),
                         mixed(DEFAULT, "retain", p))

    def test_net_effect_flips_sign_around_breakeven(self):
        p = masking()["breakeven_p"]
        below = p / 2
        above = (1 + p) / 2
        self.assertLess(mixed(DEFAULT, "clear", below),
                        mixed(DEFAULT, "retain", below))
        self.assertGreater(mixed(DEFAULT, "clear", above),
                           mixed(DEFAULT, "retain", above))


class TestDelay(unittest.TestCase):
    def test_delay_zero_is_clear_delay_budget_is_retain(self):
        for state in ("hold", "slip"):
            self.assertEqual(success(DEFAULT, "delay", state, delay=0),
                             success(DEFAULT, "clear", state))
            self.assertEqual(
                success(DEFAULT, "delay", state, delay=DEFAULT.budget),
                success(DEFAULT, "retain", state))

    def test_delay_monotone_in_each_state(self):
        hold = [success(DEFAULT, "delay", "hold", delay=d) for d in range(9)]
        slip = [success(DEFAULT, "delay", "slip", delay=d) for d in range(9)]
        self.assertEqual(hold, sorted(hold))
        self.assertEqual(slip, sorted(slip, reverse=True))

    def test_delayed_clearing_never_beats_clear_on_slip(self):
        for d in range(1, 9):
            self.assertLess(success(DEFAULT, "delay", "slip", delay=d),
                            success(DEFAULT, "clear", "slip"))


class TestAnchor(unittest.TestCase):
    def test_perfect_sensor_no_halt_recovers_oracle_on_slip(self):
        # sens=1, fp=0, halt=0: alarm at the first check, clear for free.
        self.assertEqual(
            success(DEFAULT, "anchor", "slip", sens=F(1), fp=F(0), halt=0),
            success(DEFAULT, "clear", "slip"))
        self.assertEqual(
            success(DEFAULT, "anchor", "hold", sens=F(1), fp=F(0), halt=0),
            success(DEFAULT, "retain", "hold"))

    def test_blind_sensor_is_retain(self):
        for state in ("hold", "slip"):
            self.assertEqual(
                success(DEFAULT, "anchor", state, sens=F(0), fp=F(0)),
                success(DEFAULT, "retain", state))

    def test_always_alarm_is_delayed_clear(self):
        # fp=1 on hold: alarm immediately, halt 1, then cleared.
        self.assertEqual(
            success(DEFAULT, "anchor", "hold", fp=F(1), halt=1),
            success(Params(budget=DEFAULT.budget - 1), "clear", "hold"))

    def test_sensitivity_helps_false_alarm_and_halt_hurt(self):
        base = mixed(DEFAULT, "anchor", F(1, 2))
        self.assertGreater(mixed(DEFAULT, "anchor", F(1, 2), sens=F(1)), base)
        self.assertLess(mixed(DEFAULT, "anchor", F(1, 2), fp=F(1, 2)), base)
        self.assertLess(mixed(DEFAULT, "anchor", F(1, 2), halt=2), base)
        self.assertGreater(mixed(DEFAULT, "anchor", F(1, 2), halt=0), base)

    def test_bias_scales_sensitivity_down(self):
        self.assertEqual(
            success(DEFAULT, "biased_check", "slip", bias=F(1, 2)),
            success(DEFAULT, "anchor", "slip", sens=F(3, 8)))
        # Full bias: never detects a slip, identical to retaining.
        self.assertEqual(success(DEFAULT, "biased_check", "slip", bias=F(1)),
                         success(DEFAULT, "retain", "slip"))


class TestBudgetAndSteps(unittest.TestCase):
    def test_tight_budget_reverses_clearing_verdict(self):
        tight = masking(Params(budget=6))
        loose = masking(Params(budget=12))
        self.assertLess(tight["net_balanced"], 0)
        self.assertGreater(loose["net_balanced"], 0)
        self.assertGreater(tight["breakeven_p"], loose["breakeven_p"])

    def test_expected_steps_within_budget(self):
        for pol in ("retain", "clear", "anchor", "oracle"):
            for state in ("hold", "slip"):
                steps = expected_steps(DEFAULT, pol, state)
                self.assertGreater(steps, 0)
                self.assertLessEqual(steps, DEFAULT.budget)

    def test_retain_burns_whole_budget_after_slip(self):
        self.assertGreater(expected_steps(DEFAULT, "retain", "slip"),
                           expected_steps(DEFAULT, "clear", "slip"))
        self.assertLess(expected_steps(DEFAULT, "retain", "hold"),
                        expected_steps(DEFAULT, "clear", "hold"))


class TestDynamicHazard(unittest.TestCase):
    def test_zero_hazard_matches_static_hold(self):
        self.assertEqual(dynamic_success(DEFAULT, "retain", F(0)),
                         success(DEFAULT, "retain", "hold"))
        self.assertEqual(dynamic_success(DEFAULT, "clear", F(0)),
                         success(DEFAULT, "clear", "hold"))

    def test_clear_is_hazard_invariant(self):
        values = {dynamic_success(DEFAULT, "clear", h)
                  for h in (F(0), F(1, 8), F(1, 2))}
        self.assertEqual(len(values), 1)

    def test_anchor_beats_clear_at_moderate_hazard(self):
        for hazard in (F(1, 16), F(1, 8), F(1, 4)):
            self.assertGreater(dynamic_success(DEFAULT, "anchor", hazard),
                               dynamic_success(DEFAULT, "clear", hazard))

    def test_retain_collapses_as_hazard_grows(self):
        values = [dynamic_success(DEFAULT, "retain", h)
                  for h in (F(0), F(1, 16), F(1, 8), F(1, 4), F(1, 2))]
        self.assertEqual(values, sorted(values, reverse=True))


class TestCensus(unittest.TestCase):
    def test_census_counts_consistent(self):
        c = census()
        self.assertEqual(c["cells"], 81)
        self.assertLessEqual(c["clear_wins_mix"] + c["retain_wins_mix"],
                             c["cells"])
        self.assertLessEqual(c["anchor_beats_both"], c["anchor_beats_clear"])
        self.assertGreater(c["oracle_gap_anchor"], 0)


if __name__ == "__main__":
    unittest.main()
