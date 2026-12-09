"""Focused schema and leakage tests for the official CLRS BFS exporter."""

import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("export_clrs_bfs.py")
SPEC = importlib.util.spec_from_file_location("export_clrs_bfs", MODULE_PATH)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


class OfficialBfsExportTests(unittest.TestCase):
    def example(self):
        return {
            "input_s": [1.0, 0.0, 0.0, 0.0],
            "input_A": [1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1],
            "output_pi": [0, 0, 1, 2],
            "hint_reach_h": [1, 0, 0, 0, 1, 1, 1, 1],
            "lengths": [2.0],
            "input_adj": [99.0] * 16,
            "input_pos": [99.0] * 4,
            "hint_pi_h": [99.0] * 8,
        }

    def test_export_contains_only_source_graph_and_official_targets(self):
        row = exporter.validate_example(self.example(), 0)
        self.assertEqual(set(row), {"nodes", "source", "adjacency", "predecessor", "reachable"})
        self.assertEqual(row["source"], 0)
        self.assertEqual(row["predecessor"], [0, 0, 1, 2])
        self.assertEqual(row["reachable"], [1, 1, 1, 1])

    def test_rejects_non_one_hot_source_and_asymmetric_adjacency(self):
        bad_source = self.example()
        bad_source["input_s"] = [1.0, 1.0, 0.0, 0.0]
        with self.assertRaisesRegex(ValueError, "one-hot"):
            exporter.validate_example(bad_source, 3)
        bad_adjacency = self.example()
        bad_adjacency["input_A"][1] = 0
        with self.assertRaisesRegex(ValueError, "undirected"):
            exporter.validate_example(bad_adjacency, 4)

    def test_rejects_bad_predecessor_target(self):
        bad = self.example()
        bad["output_pi"][2] = 4
        with self.assertRaisesRegex(ValueError, "predecessor index"):
            exporter.validate_example(bad, 5)


if __name__ == "__main__":
    unittest.main()
