"""Regression tests for undefined correlations and the decision rules."""
import json
import unittest

from run import CLAIMS, MODEL_ID, POLICIES, Scope, Snapshot, digest, evidence_key_for, execute, predict, validate


class UndefinedCorrelationTests(unittest.TestCase):
    def setUp(self):
        self.calls = {"a": "0", "b": "1", "c": "2", "d": "1", "e": "1", "f": "1"}
        self.rows = [("varying", m, "G", y) for m, y in zip("abc", (1., 2., 3.))]
        self.constant = [("constant", m, "G", y) for m, y in zip("def", (1., 2., 3.))]
        self.train = [("train", "a", "G", 4.), ("train", "c", "G", 6.)]

    def model_key(self, train):
        return digest(self.calls), digest(train), MODEL_ID

    def warm_snapshot(self, rows, train, envs):
        scope = Scope(envs, ("G",))
        predictions = predict(self.calls, train)
        records = {claim: validate(claim, rows, predictions, scope) for claim in CLAIMS}
        return Snapshot(scope, self.model_key(train), predictions,
                        evidence_key_for(predictions, digest(rows)), records)

    def outcomes(self, base, rows, train, envs, readable=True):
        target = Scope(envs, ("G",))
        return {policy: execute(policy, self.calls, self.model_key(train), train, rows,
                                digest(rows), base, target, True, readable)
                for policy in POLICIES}

    def assert_undefined_stop(self, runs):
        for policy, result in runs.items():
            with self.subTest(policy=policy):
                self.assertEqual(result["statuses"], {"universal": True, "mean_r": False, "pooled_r": False})
                self.assertEqual(result["decision"], "stop")
                self.assertEqual(result["values"], {"universal": 1., "mean_r": None, "pooled_r": None})
                self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_three_constant_predictions_after_rebuild_and_cache_hit(self):
        # Three distinct observed yields, three identical positive predictions from a flat fit.
        flat_train = [("train", "a", "G", 5.), ("train", "c", "G", 5.)]
        envs = ("varying",)
        base = self.warm_snapshot(self.rows, self.train, envs)
        rebuilt = self.outcomes(base, self.rows, flat_train, envs)
        self.assert_undefined_stop(rebuilt)
        self.assertTrue(all(r["builds"] == 1 for r in rebuilt.values()))
        self.assertTrue(all(set(r["actions"].values()) == {"validate"} for r in rebuilt.values()))
        warm_flat = self.warm_snapshot(self.rows, flat_train, envs)
        cached = self.outcomes(warm_flat, self.rows, flat_train, envs)
        self.assert_undefined_stop(cached)
        for policy in ("key", "components", "rules"):
            self.assertEqual(set(cached[policy]["actions"].values()), {"key-hit"})
        self.assertEqual(set(cached["full"]["actions"].values()), {"validate"})

    def test_restricting_undefined_component_can_preserve_or_clear_failure(self):
        rows = self.rows + self.constant
        envs = ("constant", "varying")
        base = self.warm_snapshot(rows, self.train, envs)
        self.assertEqual(base.records["mean_r"].pieces, {"constant": None, "varying": 1.})
        self.assert_undefined_stop(self.outcomes(base, rows, self.train, envs))
        self.assert_undefined_stop(self.outcomes(base, rows, self.train, ("constant",)))
        restored = self.outcomes(base, rows, self.train, ("varying",))
        for policy, result in restored.items():
            with self.subTest(policy=policy):
                self.assertEqual(result["decision"], "accept")
                self.assertTrue(all(result["statuses"].values()))
                self.assertEqual(result["values"]["mean_r"], 1.)
                self.assertEqual(result["values"]["pooled_r"], 1.)
        self.assertEqual(restored["rules"]["actions"]["mean_r"], "derive")
        self.assertEqual(restored["components"]["actions"]["mean_r"], "component-hits")
        self.assertEqual(restored["rules"]["actions"]["pooled_r"], "validate")

    def test_readable_but_too_small_differs_from_unavailable(self):
        rows = self.rows[:2]
        envs = ("varying",)
        base = self.warm_snapshot(rows, self.train, envs)
        self.assert_undefined_stop(self.outcomes(base, rows, self.train, envs))
        for result in self.outcomes(base, rows, self.train, envs, readable=False).values():
            self.assertEqual(result["decision"], "defer")
            self.assertEqual(result["actions"], {})
            self.assertEqual(result["values"], {})

    def test_constant_observed_yields(self):
        rows = [(env, name, group, 5.) for env, name, group, _ in self.rows]
        envs = ("varying",)
        base = self.warm_snapshot(rows, self.train, envs)
        self.assert_undefined_stop(self.outcomes(base, rows, self.train, envs))

    def test_constant_training_dosage_gives_intercept_only(self):
        train = [("train", "d", "G", 4.), ("train", "e", "G", 6.)]
        self.assertEqual(set(predict(self.calls, train).values()), {5.})
        envs = ("varying",)
        base = self.warm_snapshot(self.rows, self.train, envs)
        self.assert_undefined_stop(self.outcomes(base, self.rows, train, envs))


if __name__ == "__main__":
    unittest.main()
