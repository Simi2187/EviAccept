"""Exercise the production execution paths with a hand-solvable correlation at zero."""
import math
from independent_check import measures
from run import CLAIMS, POLICIES, Scope, Snapshot, evidence_key_for, execute, predict, validate


def check():
    calls = {"p": "0", "q": "1", "r": "2"}
    train = [("train", n, "f", float(i)) for i, n in enumerate(calls, 1)]
    preds = predict(calls, train)
    source, target = Scope(("a", "b"), ("f",)), Scope(("b",), ("f",))
    cases = [(math.nextafter(1., 0.), False), (1., True), (math.nextafter(1., 2.), True)]
    for last, expected in cases:
        sign = (last > 1.) - (last < 1.)
        observations = (1., 0., last)
        pairs = list(zip((1., 2., 3.), observations))
        # The covariance numerator has the sign of last - 1.
        rows = [(e, n, "f", v) for e in source.envs for n, v in zip(calls, observations)]
        records = {k: validate(k, rows, preds, source) for k in CLAIMS}
        base = Snapshot(source, ("fit",), preds, evidence_key_for(preds, "obs"), records)
        independent = measures([pairs])
        for name in ("mean_r", "pooled_r"):
            v = independent[name]
            assert (v > 0) - (v < 0) == sign
        for policy in POLICIES:
            outcome = execute(policy, calls, ("fit",), train, rows, "obs", base, target, True, True)
            for name in ("mean_r", "pooled_r"):
                v = outcome["values"][name]
                assert (v > 0) - (v < 0) == sign
            assert outcome["statuses"] == {"universal": True, "mean_r": expected, "pooled_r": expected}
            assert outcome["decision"] == ("accept" if expected else "stop")
        print(last.hex(), "accept" if expected else "stop")


if __name__ == "__main__":
    check()
