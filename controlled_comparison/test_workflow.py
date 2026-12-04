"""Regression checks for auditability, restart and environment-level invalidation."""
import copy
import unittest
from pathlib import Path

from read_evidence import audit, digest, load
from workflow_followup import granularity, resume


class WorkflowEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("results.json")
        if not path.exists():
            raise unittest.SkipTest("run controlled_comparison/run.py --output controlled_comparison/results.json first")
        cls.base = load(path)

    def test_seven_sources_recover_published_mean(self):
        pieces = audit(self.base)
        self.assertEqual(len(pieces), 7)
        self.assertNotIn("2012_IA", pieces)
        root = self.base["manifest"]["roots"]["mean_r"]
        self.assertEqual(self.base["records"][root]["value"], 0.020873086595433632)

    def test_edited_source_record_is_detected(self):
        broken = copy.deepcopy(self.base)
        mean = broken["records"][broken["manifest"]["roots"]["mean_r"]]
        broken["records"][mean["parents"][0]]["value"] = 0.
        with self.assertRaisesRegex(ValueError, "identifier mismatch"):
            audit(broken)

    def test_duplicate_parent_rejected_even_with_updated_hashes(self):
        broken = copy.deepcopy(self.base)
        manifest = broken["manifest"]
        mean = broken["records"].pop(manifest["roots"]["mean_r"])
        mean["parents"][1] = mean["parents"][0]
        root = digest(mean)
        broken["records"][root] = mean
        manifest["roots"]["mean_r"] = root
        broken["manifest_id"] = digest(manifest)
        with self.assertRaisesRegex(ValueError, "Duplicate environment"):
            audit(broken)

    def test_second_change_reads_prior_quality_and_recomputes_correlations(self):
        result = resume(self.base, "NAM 10")
        self.assertEqual(result["incoming_checkpoint_id"], self.base["manifest_id"])
        self.assertEqual(result["incremental"]["builds"], 0)
        self.assertEqual(result["clean"]["builds"], 1)
        self.assertEqual(result["incremental"]["actions"],
                         {"universal": "reuse", "mean_r": "validate", "pooled_r": "validate"})
        self.assertEqual(result["incremental"]["values"], result["clean"]["values"])
        parent = self.base["manifest"]["roots"]["universal"]
        self.assertEqual(result["record_use"]["universal"]["evidence_parents"], [parent])
        for claim in ("mean_r", "pooled_r"):
            self.assertEqual(result["record_use"][claim]["evidence_parents"], [])

    def test_dependency_granularity_and_retained_edit_control(self):
        results = granularity()
        original = results["restriction"]["clean"]["values"]
        for name, expected in (("restriction", (1, 1)), ("excluded_yield", (3, 1)), ("retained_yield", (3, 3))):
            case = results[name]
            calls = tuple(list(case[method]["actions"].values()).count("validate") for method in ("whole", "environment"))
            self.assertEqual(calls, expected)
            self.assertEqual(case["environment"]["values"], case["clean"]["values"])
        self.assertEqual(original, results["excluded_yield"]["clean"]["values"])
        self.assertNotEqual(original["mean_r"], results["retained_yield"]["clean"]["values"]["mean_r"])


if __name__ == "__main__":
    unittest.main()
