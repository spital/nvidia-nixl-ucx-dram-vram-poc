from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from python.run_128b import generation_sample


ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_result_json_is_valid(self) -> None:
        for path in sorted((ROOT / "results").glob("*.json")):
            with self.subTest(path=path.name):
                result = json.loads(path.read_text())
                self.assertIsInstance(result, dict)
                self.assertEqual(result["schema_version"], 1)
                self.assertIn("git_commit", result["provenance"])
                self.assertFalse(
                    result["provenance"][
                        "git_worktree_dirty_before_capture"
                    ]
                )

    def test_inference_help_has_required_controls(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "python" / "run_128b.py"), "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        for option in ("--model", "--max-tokens", "--repetitions", "--output"):
            self.assertIn(option, result.stdout)

    def test_no_machine_specific_paths_are_tracked(self) -> None:
        forbidden = "|".join(("/" + "shared", "cuda-12[.]9"))
        result = subprocess.run(
            ["git", "grep", "-nE", forbidden, "--", "."],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1, result.stdout)

        result = subprocess.run(
            [
                "git",
                "grep",
                "-n",
                "/" + "dev/shm",
                "--",
                "CMakeLists.txt",
                "python",
                "scripts",
                "src",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1, result.stdout)

    def test_readme_relative_links_resolve(self) -> None:
        pattern = re.compile(r"\[[^]]+\]\(([^)]+)\)")
        for readme in (ROOT / "README.md", ROOT / "python_simple" / "README.md"):
            for target in pattern.findall(readme.read_text()):
                if "://" in target or target.startswith("#"):
                    continue
                path_text = target.split("#", 1)[0]
                with self.subTest(readme=readme.name, target=target):
                    self.assertTrue((readme.parent / path_text).exists())

    def test_direct_dependencies_are_exactly_pinned(self) -> None:
        requirement_lines = [
            line
            for line in (ROOT / "requirements.txt").read_text().splitlines()
            if line and not line.startswith("#")
        ]
        self.assertTrue(requirement_lines)
        self.assertTrue(all("==" in line for line in requirement_lines))

    def test_inference_metrics_do_not_mix_clock_domains(self) -> None:
        metrics = SimpleNamespace(
            first_token_latency=5.2,
            queued_ts=100.0,
            scheduled_ts=100.1,
            first_token_ts=105.0,
            last_token_ts=120.0,
        )
        request = SimpleNamespace(
            outputs=[
                SimpleNamespace(text="ok", token_ids=list(range(8)))
            ],
            prompt_token_ids=list(range(6)),
            metrics=metrics,
        )
        llm = SimpleNamespace(generate=lambda *_: [request])
        with patch(
            "python.run_128b.time.perf_counter",
            side_effect=[10.0, 30.0],
        ):
            sample = generation_sample(llm, object(), "prompt")

        self.assertEqual(sample["time_to_first_token_seconds"], 5.2)
        self.assertAlmostEqual(sample["engine_queue_seconds"], 0.1)
        self.assertAlmostEqual(sample["engine_prefill_seconds"], 4.9)
        self.assertEqual(sample["decode_seconds"], 15.0)


if __name__ == "__main__":
    unittest.main()
