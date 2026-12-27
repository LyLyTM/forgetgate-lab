"""Print the 10 exact benchmark tables for forgetgate-lab."""

from fractions import Fraction as F

from forgetgate.core import (DEFAULT, Params, census, dynamic_success,
                             expected_steps, masking, mixed, success)

POLICIES = ("retain", "clear", "anchor", "biased_check", "oracle")


def fmt(x) -> str:
    return f"{float(x):.4f}"


def table1() -> None:
    print("== 1. Conditional success (hold / slip / balanced mix) ==")
    for pol in POLICIES:
        print(f"{pol:14s} hold {fmt(success(DEFAULT, pol, 'hold'))}  "
              f"slip {fmt(success(DEFAULT, pol, 'slip'))}  "
              f"mix {fmt(mixed(DEFAULT, pol, F(1, 2)))}")
    m = masking()
    print("clearing gain after slip", fmt(m["gain_slip"]),
          "| loss on hold", fmt(m["loss_hold"]),
          "| net balanced", fmt(m["net_balanced"]),
          "| break-even p_slip", fmt(m["breakeven_p"]))


def table2() -> None:
    print("\n== 2. Slip share sweep (net effect flips sign) ==")
    for p in (F(0), F(1, 4), F(1, 3), F(1, 2), F(3, 4), F(1)):
        row = "  ".join(f"{pol} {fmt(mixed(DEFAULT, pol, p))}"
                        for pol in ("retain", "clear", "anchor", "oracle"))
        print(f"p_slip={str(p):4s} {row}")


def table3() -> None:
    print("\n== 3. Delayed clearing drains the budget ==")
    for d in range(0, 9):
        print(f"delay {d}  hold {fmt(success(DEFAULT, 'delay', 'hold', delay=d))}"
              f"  slip {fmt(success(DEFAULT, 'delay', 'slip', delay=d))}"
              f"  mix {fmt((success(DEFAULT, 'delay', 'hold', delay=d) + success(DEFAULT, 'delay', 'slip', delay=d)) / 2)}")


def table4() -> None:
    print("\n== 4. Anchor sensor grid (balanced mix, halt=1) ==")
    for sens in (F(1, 4), F(1, 2), F(3, 4), F(1)):
        cells = "  ".join(
            f"fp={fp}: {fmt(mixed(DEFAULT, 'anchor', F(1, 2), sens=sens, fp=fp))}"
            for fp in (F(0), F(1, 8), F(1, 4), F(1, 2)))
        print(f"sens={sens}  {cells}")
    print("clear baseline", fmt(mixed(DEFAULT, "clear", F(1, 2))),
          "| retain baseline", fmt(mixed(DEFAULT, "retain", F(1, 2))))


def table5() -> None:
    print("\n== 5. Halt cost of preemption (sens=3/4, fp=1/8) ==")
    for halt in (0, 1, 2, 3):
        print(f"halt {halt}  mix {fmt(mixed(DEFAULT, 'anchor', F(1, 2), halt=halt))}"
              f"  slip {fmt(success(DEFAULT, 'anchor', 'slip', halt=halt))}")


def table6() -> None:
    print("\n== 6. Dialogue bias in the visual check ==")
    for bias in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        print(f"bias {str(bias):4s}  mix {fmt(mixed(DEFAULT, 'biased_check', F(1, 2), bias=bias))}"
              f"  slip {fmt(success(DEFAULT, 'biased_check', 'slip', bias=bias))}")


def table7() -> None:
    print("\n== 7. Budget sweep: masking decomposition ==")
    for budget in (6, 8, 10, 12, 16):
        prm = Params(budget=budget)
        m = masking(prm)
        print(f"budget {budget:2d}  gain {fmt(m['gain_slip'])}  "
              f"loss {fmt(m['loss_hold'])}  net {fmt(m['net_balanced'])}  "
              f"break-even {fmt(m['breakeven_p'])}  "
              f"anchor {fmt(mixed(prm, 'anchor', F(1, 2)))}  "
              f"clear {fmt(mixed(prm, 'clear', F(1, 2)))}")


def table8() -> None:
    print("\n== 8. Expected steps consumed (budget-capped) ==")
    for pol in ("retain", "clear", "anchor", "oracle"):
        print(f"{pol:8s} hold {fmt(expected_steps(DEFAULT, pol, 'hold'))}"
              f"  slip {fmt(expected_steps(DEFAULT, pol, 'slip'))}")
    for d in (0, 2, 4, 8):
        print(f"delay {d}  hold {fmt(expected_steps(DEFAULT, 'delay', 'hold', delay=d))}"
              f"  slip {fmt(expected_steps(DEFAULT, 'delay', 'slip', delay=d))}")


def table9() -> None:
    print("\n== 9. Slip hazard mid-task (starts holding) ==")
    for hazard in (F(0), F(1, 16), F(1, 8), F(1, 4), F(1, 2)):
        row = "  ".join(
            f"{pol} {fmt(dynamic_success(DEFAULT, pol, hazard))}"
            for pol in ("retain", "clear", "anchor", "oracle"))
        print(f"hazard={str(hazard):5s} {row}")


def table10() -> None:
    print("\n== 10. Census over 81 parameter cells ==")
    c = census()
    for key, value in c.items():
        print(f"{key:20s} {fmt(value) if isinstance(value, F) else value}")


if __name__ == "__main__":
    for table in (table1, table2, table3, table4, table5, table6, table7,
                  table8, table9, table10):
        table()
