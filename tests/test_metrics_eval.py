"""Unit tests for SSR evaluation metrics (SR, SFR, MSR, AP, PFCF)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

from ssr_mjlab.learning.metrics import EvalMetricsAccumulator

_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from eval import evaluate_policy  # noqa: E402


class _MockHeightField:
    def compute_support_deficiency(self, points_xy, foot_yaw, sole_z=None, eps_h=0.03):
        out = torch.zeros(points_xy.shape[:-1], device=points_xy.device)
        out[..., 0] = 0.20  # safe foothold (< 0.25, support ratio 0.80 > 0.75)
        out[..., 1] = 0.30  # unsafe foothold (>= 0.25, support ratio 0.70)
        return out


class _MockSiteData:
    def __init__(self, device):
        self.site_quat_w = torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
             [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]],
            device=device,
        )


class _MockEnv:
    def __init__(self, device="cpu"):
        self.heightfield = _MockHeightField()
        self.foot_site_ids = [0, 1]
        self.scene = {"robot": type("R", (), {"data": _MockSiteData(device)})()}
        self.foot_sole_pos_w = torch.zeros(2, 2, 3, device=device)
        self.foot_contacts_binary = torch.ones(2, 2, dtype=torch.bool, device=device)
        self.foot_contact_forces_w = torch.tensor(
            [[[0.0, 0.0, 300.0], [0.0, 0.0, 200.0]],
             [[0.0, 0.0, 450.0], [0.0, 0.0, 150.0]]],
            device=device,
        )


class TestMetricsEval(unittest.TestCase):
    def test_eval_metrics_accumulator_exact_values(self) -> None:
        acc = EvalMetricsAccumulator(num_envs=2, device="cpu")
        env = _MockEnv("cpu")
        torques = torch.ones(2, 21) * 10.0
        dof_vel = torch.ones(2, 21) * 2.0  # power per step = 21 * 20 = 420 W

        # Step 1: 1 timeout success on terrain 0, 1 termination failure on terrain 1
        acc.record_step(
            env=env,
            torques=torques,
            dof_vel=dof_vel,
            dones=torch.tensor([True, True]),
            terminated=torch.tensor([False, True]),
            time_outs=torch.tensor([True, False]),
            terrain_types=torch.tensor([0, 1]),
        )
        summary = acc.summarize()
        overall = summary["overall"]
        self.assertEqual(overall["episodes"], 2)
        self.assertAlmostEqual(overall["SR"], 0.5, delta=1e-6)
        self.assertAlmostEqual(overall["SFR"], 0.5, delta=1e-6)  # 1 of 2 feet < 0.25
        self.assertAlmostEqual(overall["MSR"], 0.75, delta=1e-5)  # mean(1 - [0.20, 0.30])
        self.assertAlmostEqual(overall["AP"], 420.0, delta=1e-4)
        self.assertAlmostEqual(overall["PFCF"], 375.0, delta=1e-4)  # mean(300, 450)
        for tname in ("slope", "stairs"):
            pt = summary["per_terrain"][tname]
            for key in ("episodes", "SR", "SFR", "MSR", "AP", "PFCF"):
                self.assertIn(key, pt)
            self.assertAlmostEqual(pt["SFR"], 0.5, delta=1e-6)
            self.assertAlmostEqual(pt["MSR"], 0.75, delta=1e-5)
            self.assertAlmostEqual(pt["AP"], 420.0, delta=1e-4)

    def test_evaluate_policy_live_smoke(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        summary = evaluate_policy(
            checkpoint=None,
            num_envs=5,
            steps=10,
            num_levels=2,
            cols_per_type=1,
            enable_depth=True,
            device=device,
        )
        overall = summary["overall"]
        self.assertIn("SR", overall)
        self.assertIn("SFR", overall)
        self.assertIn("MSR", overall)
        self.assertIn("AP", overall)
        self.assertIn("PFCF", overall)
        self.assertGreaterEqual(overall["AP"], 0.0)
        self.assertGreaterEqual(overall["MSR"], 0.0)
        self.assertLessEqual(overall["MSR"], 1.0)

    def test_evaluate_policy_pre_reset_pfcf_and_zero_stance_sfr(self) -> None:
        acc = EvalMetricsAccumulator(num_envs=1, device="cpu")
        env = _MockEnv("cpu")
        # Override live post-reset forces to zero, pass non-zero pre-reset forces -> PFCF must capture 612 N!
        env.foot_contact_forces_w = torch.zeros(1, 2, 3)
        acc.record_step(
            env=env,
            torques=torch.zeros(1, 21),
            dof_vel=torch.zeros(1, 21),
            dones=torch.tensor([True]),
            terminated=torch.tensor([True]),
            time_outs=torch.tensor([False]),
            terrain_types=torch.tensor([0]),
            foot_pos_w=torch.zeros(1, 2, 3),
            foot_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
            foot_contacts=torch.zeros(1, 2, dtype=torch.bool),
            foot_forces_w=torch.tensor([[[0.0, 0.0, 612.0], [0.0, 0.0, 100.0]]]),
        )
        summary = acc.summarize()["overall"]
        self.assertAlmostEqual(summary["PFCF"], 612.0, delta=1e-4)
        self.assertAlmostEqual(summary["SFR"], 0.0, delta=1e-6)
        self.assertAlmostEqual(summary["MSR"], 0.0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
