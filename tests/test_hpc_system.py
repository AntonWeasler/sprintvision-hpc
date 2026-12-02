import unittest
from hpc_system import bytes_to_gib, get_runtime_telemetry, build_hpc_report_markdown

class HpcSystemTests(unittest.TestCase):
    def test_bytes_to_gib(self):
        self.assertEqual(bytes_to_gib(None), "Not available")
        self.assertEqual(bytes_to_gib(1024 ** 3), "1.00 GiB")

    def test_runtime_snapshot_has_expected_fields(self):
        data = get_runtime_telemetry()
        self.assertIn("python", data)
        self.assertIn("platform", data)
        self.assertIn("container_cpu_quota_cores", data)

    def test_report_does_not_invent_results(self):
        report = build_hpc_report_markdown(runtime={"python": "3.11"}, benchmark={})
        self.assertIn("not collected yet", report)
        self.assertIn("no speedup", report.lower())

if __name__ == "__main__":
    unittest.main()
