"""Qualification and diagnostic tests for the two assurance examples."""
import unittest

from assurance_examples import mapping_example, quality_example
from quality import QUALITY, DistanceFromPopulationMean, FiniteRange, registration


class RestrictionTests(unittest.TestCase):
    def test_fixed_range_check_and_context_read(self):
        for program, action, decision in ((QUALITY, "reuse", "accept"),
                                          (DistanceFromPopulationMean("qc-v1", 6.), "validate", "stop")):
            with self.subTest(program=program):
                trace = quality_example(program)
                self.assertTrue(trace["old_quality_pass"])
                result = trace["policies"]["rules"]
                self.assertEqual(result["actions"]["universal"], action)
                self.assertEqual(result["statuses"]["universal"], decision == "accept")
                for outcome in trace["policies"].values():
                    self.assertEqual(outcome["decision"], decision)
                    self.assertEqual(outcome["statuses"], trace["policies"]["full"]["statuses"])
                if action == "reuse":
                    self.assertEqual(result["restriction_basis"], registration(program)["key"])
                else:
                    self.assertNotIn("restriction_basis", result)

    def test_changed_version_parameters_or_form_triggers_fresh_validation(self):
        for target, expected in ((FiniteRange("v2", 0.), True),
                                 (FiniteRange(QUALITY.version, 1.), False),
                                 (DistanceFromPopulationMean(QUALITY.version, 6.), False)):
            with self.subTest(target=target):
                results = quality_example(QUALITY, target)["policies"]
                self.assertEqual(results["rules"]["actions"]["universal"], "validate")
                self.assertEqual(results["rules"]["statuses"]["universal"], expected)
                self.assertEqual(results["rules"]["statuses"], results["full"]["statuses"])

    def test_missing_binding_requires_validation(self):
        results = quality_example(QUALITY, strip_binding=True)["policies"]
        self.assertEqual(results["rules"]["actions"]["universal"], "validate")
        self.assertEqual(results["rules"]["decision"], results["full"]["decision"])

    def test_unrecognised_form_cannot_self_declare(self):
        with self.assertRaises(ValueError):
            registration({"row_local": True})


class MappingDiagnosisTests(unittest.TestCase):
    def test_observation_map_join_distinguishes_repair_routes(self):
        trace = mapping_example()
        self.assertEqual(trace["target_plot_rows"], 2)
        self.assertEqual(trace["before_usable"], ["CG65/CG108"])
        self.assertEqual(trace["after_usable"], [])
        self.assertEqual(trace["after_exclusion"]["reason"], "no_usable_target_material")
        self.assertEqual(trace["same_observations_original_map_first_attempt"]["reason"], "schedule_missing_prediction")
        after_retry = trace["same_observations_original_map_after_retry"]
        self.assertEqual(after_retry["reason"], "planning_failure")
        self.assertEqual(after_retry["missing_prediction_ids"], ["CG65/CG108"])
        self.assertEqual(trace["same_observations_original_map_if_prediction_present"]["reason"], "covered")


if __name__ == "__main__":
    unittest.main()
