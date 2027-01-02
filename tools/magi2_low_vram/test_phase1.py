import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__ is None:  # embedded Python (_pth) does not add the script dir
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase1

PERF = ("[tela:perf] enc=1.12s dit=48.25s vae=3.80s total=54.00s peak_vram=7.32GiB "
        "magi2_steps=6 magi2_qtip=1 magi2_loras=1 tiers=vram:0,tier1:2,tier2:574")


class BenchTest(unittest.TestCase):
    def test_arguments(self):
        for case, (steps, cache) in phase1.CASES.items():
            args = phase1.render_args(["render", "--prompt", "a & b"], case, 42, r"D:\a b\l.safetensors", "a.mp4")
            self.assertEqual(args[args.index("--steps") + 1], str(steps))
            self.assertEqual(args[args.index("--step-cache") + 1], cache)
            self.assertIn(r"D:\a b\l.safetensors:1.0", args)
        for arg in ("--steps=8", "--seed", "--knots", "--reuse-schedule", "--resume-step", "--lora"):
            with self.assertRaises(ValueError):
                phase1.render_args(["render", arg], "4-off", 42, "x", "v")

    def test_cache(self):
        log = "action=enabled mode=tea steps=6\nmode=tea action=compute\nmode=tea action=skip\n" + PERF
        result = phase1.metrics(log, "6-tea")
        self.assertEqual(result["cache_hits"], 1)
        self.assertEqual(result["dit_s"], 48.25)
        self.assertTrue(result["qtip"])
        self.assertIsNone(phase1.metrics(PERF, "6-tea")["cache_hits"])
        self.assertEqual(phase1.metrics(log.replace("skip", "compute"), "6-tea")["cache_hits"], 0)
        for invalid in ("", PERF.replace("steps=6", "steps=4"), PERF.replace("loras=1", "loras=0")):
            with self.assertRaises(ValueError):
                phase1.metrics(invalid, "6-off")

    def test_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.sqlite"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start, end, bytes, copyKind);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0,2000000,512,1),(0,4000000,1024,2);
                CREATE TABLE NVTX_EVENTS (start, end, text);
                INSERT INTO NVTX_EVENTS VALUES (0,3000000,'tela.io.direct'),(1,1000001,'tela.io.direct');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start, end, demangledName);
                CREATE TABLE StringIds (id, value);
                INSERT INTO StringIds VALUES (3,'tela::magi2::qtip::unpack_rows<512>');
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1000000,3);
            """)
            db.close()
            self.assertEqual(phase1.trace_metrics(path), {
                "h2d_bytes": 512, "h2d_sum_s": 0.002, "tela.io.direct_sum_s": 0.004, "qtip_unpack_sum_s": 0.001})

    def test_matrix(self):
        def render(cmd, stdout, **kwargs):
            steps = cmd[cmd.index("--steps") + 1]
            Path(cmd[-1]).write_bytes(b"fixture")
            stdout.write(PERF.replace("steps=6", "steps=" + steps).encode())

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lora = root / "demo.safetensors"
            lora.touch()
            out = root / "results"
            args = ["phase1", "--dmd2", str(lora), "--out", str(out), "--repeat", "2",
                    "--cases", "6-off", "4-off", "--", "render"]
            with patch("sys.argv", args), patch("subprocess.run", side_effect=render):
                phase1.main()
                with self.assertRaises(FileExistsError):
                    phase1.main()
            rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
            self.assertEqual([row["case"] for row in rows], ["6-off", "4-off", "4-off", "6-off"])


if __name__ == "__main__":
    unittest.main()
