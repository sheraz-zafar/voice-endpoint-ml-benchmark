"""Synthetic voice endpoint rollout gate (not production sign-off).

Run from the repository root:
  python3 rollout_gate.py --max-interrupt 0.30 --max-false-hold 0.25
  python3 -m doctest rollout_gate.py

The first command exits 1: both aggregate limits pass, but two noisy
slices fail. Set limits before evaluation; don't tune on the held-out rows.
Rates are fractions from 0 to 1. Exit 0 means every applicable synthetic
check passed, 1 means at least one failed, and 2 is invalid CLI input.
"""
import argparse
import math
from fractions import Fraction

from endpoint import GROUPS, run


def check_counts(errors, correct, limit):
    """Use exact counts rather than rounded rates at the boundary.

    >>> check_counts(1, 9, Fraction("0.1"))
    True
    >>> check_counts(1, 9, Fraction("0.09999"))
    False
    >>> check_counts(0, 0, Fraction("0.1")) is None
    True
    """
    total = errors + correct
    return Fraction(errors, total) <= limit if total else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-interrupt", type=Fraction, required=True)
    parser.add_argument("--max-false-hold", type=Fraction, required=True)
    parser.add_argument("--interruption-cost", type=float, default=4)
    args = parser.parse_args()
    if not all(0 <= x <= 1 for x in (args.max_interrupt, args.max_false_hold)):
        parser.error("rate limits must be between 0 and 1")
    if not math.isfinite(args.interruption_cost) or args.interruption_cost <= 0:
        parser.error("interruption cost must be positive and finite")

    model = run(args.interruption_cost)["results"]["logistic_model"]
    slices = model["test_by_scenario"]
    if set(slices) != set(GROUPS["test"]):
        print("FAIL: expected held-out scenario families missing or changed")
        return 1

    print("Synthetic held-out stress test; not a production rollout decision.")
    failed = False
    for scope, counts in [("overall", model["test"]), *sorted(slices.items())]:
        for metric, errors, correct, limit in (
            ("interrupt", counts["fp"], counts["tn"], args.max_interrupt),
            ("false_hold", counts["fn"], counts["tp"], args.max_false_hold),
        ):
            result = check_counts(errors, correct, limit)
            total = errors + correct
            # A one-class slice can only measure the metric for that class.
            status = "N/A (no eligible rows)" if result is None else "PASS" if result else "FAIL"
            if result is False or (scope == "overall" and result is None):
                failed = True
            print(f"{scope:13} {metric:10} {errors:3}/{total:<3} "
                  f"max={float(limit):.2%} {status}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
