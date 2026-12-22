import csv
import tempfile
import unittest
from pathlib import Path

from skyspark_export import build_plan, render_chunk


def csv_file(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class SkySparkExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.csv"
        self.results = self.root / "results.csv"
        self.schema = self.root / "schema.csv"
        csv_file(self.schema, ["bmspoint", "power", "sensor"], [])
        csv_file(
            self.source,
            ["id", "haystackCur", "equipRef", "navName"],
            [
                {"id": "@p:demo:r:aaa-bbb Point A", "haystackCur": "A.POWER", "equipRef": "", "navName": "POWER"},
                {"id": "@p:demo:r:ccc-ddd Point B", "haystackCur": "", "equipRef": "", "navName": "MISSING"},
            ],
        )

    def test_legacy_results_match_by_identity_not_row_order(self):
        csv_file(
            self.results,
            ["haystackCur", "equipRef", "navName", "labels", "archtype"],
            [
                {"haystackCur": "nan", "equipRef": "nan", "navName": "MISSING", "labels": "sensor", "archtype": ""},
                {"haystackCur": "A.POWER", "equipRef": "nan", "navName": "POWER", "labels": "power, sensor", "archtype": "elecPower"},
            ],
        )
        plan, skipped, project = build_plan(self.source, self.results, self.schema)
        self.assertEqual(project, "demo")
        self.assertEqual([row["id"] for row in plan], ["@p:demo:r:aaa-bbb"])
        self.assertEqual(skipped[0]["reason"], "missing haystackCur in source export")
        axon = render_chunk(plan, project, 1)
        self.assertIn("readById(@p:demo:r:aaa-bbb, false)", axon)
        self.assertIn('set("power", marker())', axon)
        self.assertIn('set("mlArchElecPower", marker())', axon)
        self.assertIn("commit(diff(r0, c0))", axon)
        self.assertNotIn("remove()", axon)

    def test_id_bearing_result_rejects_mismatched_point(self):
        csv_file(
            self.results,
            ["id", "haystackCur", "equipRef", "navName", "labels", "archtype"],
            [
                {"id": "@p:demo:r:aaa-bbb", "haystackCur": "WRONG", "equipRef": "", "navName": "POWER", "labels": "power", "archtype": ""},
            ],
        )
        with self.assertRaisesRegex(ValueError, "does not match source"):
            build_plan(self.source, self.results, self.schema)


if __name__ == "__main__":
    unittest.main()
