import sys
from pathlib import Path
import unittest

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1 import SPEED, gpu_summary, metrics, render_args
from test_phase1 import PERF


class SpeedTests(unittest.TestCase):
    def test_gpu_summary(self):
        rows = ["t, 80, 300, 8, Not Active, Not Active", "t, 90, 210, 85, Active, Not Active",
                "t, 85, 1590, 90, Not Active, Active"]
        self.assertEqual(gpu_summary(rows), dict(peak_c=90, busy_sm_mhz=900, thermal_samples=2, samples=3))
        self.assertIsNone(gpu_summary(rows[:1] + ["t, 70, 1420, 93, N/A, Not Active"])["thermal_samples"])
        self.assertIsNone(gpu_summary([])["thermal_samples"])

    def test_paths(self):
        log = PERF + " magi2_spark=0/6 qtip_selective=0 qtip_block=0 qtip_slots=3"
        for case, flags in SPEED.items():
            args = render_args(["render"], case, 42, "dmd2", "out")
            self.assertEqual(args[args.index(flags[0]) + 1], flags[1])
            depth = flags[1] if "prefetch" in case else "-1"
            fields = (f" qtip_direct={int(case == '6-direct')} qtip_fused={int(case == '6-fused')}"
                      f" qtip_prefetch={-2 if depth == 'auto' else depth}")
            self.assertEqual(metrics(log + fields, case)["ring_slots"], 3)
            with self.assertRaises(ValueError):
                metrics(log + fields, "6-dense")
            with self.assertRaises(ValueError):
                metrics(log, case)
            with self.assertRaises(ValueError):
                render_args(["render", flags[0]], case, 42, "dmd2", "out")


if __name__ == "__main__":
    unittest.main()
