"""Tests for SsrLogger, TensorBoard tag hierarchy, YAML config dumps, and timestamped run dirs."""

from __future__ import annotations

import datetime
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
import yaml

from ssr_mjlab.learning import SsrLogger, SsrTrainCfg, resolve_run_log_dir
from ssr_mjlab.learning.distributed import DistContext


class TestSsrLogger(unittest.TestCase):
    def test_resolve_run_log_dir_timestamp_and_run_name(self) -> None:
        fixed_now = datetime.datetime(2026, 12, 15, 10, 30, 45)
        p1 = resolve_run_log_dir(Path("runs/ssr_x2_ultra"), now=fixed_now)
        self.assertEqual(p1, Path("runs/ssr_x2_ultra/2026-12-15_10-30-45"))

        p2 = resolve_run_log_dir("runs/ssr_x2_ultra", run_name="amp_v1", now=fixed_now)
        self.assertEqual(p2, Path("runs/ssr_x2_ultra/2026-12-15_10-30-45_amp_v1"))

    def test_logger_tensorboard_tags_yaml_and_console(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "2026-12-15_10-30-45_test"
            cfg = SsrTrainCfg(
                num_envs=4,
                num_steps_per_iter=4,
                max_iterations=2,
                use_amp=False,
                log_dir=str(log_dir),
                run_name="test",
                log_interval=1,
            )
            ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")
            logger = SsrLogger(
                log_dir=log_dir,
                cfg=cfg,
                env_cfg={"num_envs": 4, "step_dt": 0.02, "path": Path("/tmp/a")},
                num_envs=4,
                dist_ctx=ctx,
                device="cpu",
            )
            logger.init_logging_writer()

            # Check YAML dumps
            train_yaml = log_dir / "params" / "train.yaml"
            env_yaml = log_dir / "params" / "env.yaml"
            self.assertTrue(train_yaml.is_file())
            self.assertTrue(env_yaml.is_file())
            loaded_train = yaml.safe_load(train_yaml.read_text(encoding="utf-8"))
            self.assertEqual(loaded_train["run_name"], "test")
            self.assertEqual(loaded_train["num_steps_per_iter"], 4)

            # Feed 4 steps with 2 completed episodes on step 3
            for step in range(4):
                dones = torch.tensor(
                    [step == 2, step == 3, False, False], dtype=torch.bool
                )
                rewards = {
                    "locomotion": torch.full((4,), 0.5),
                    "foothold": torch.full((4,), 0.2),
                    "style": torch.zeros(4),
                }
                extras = {
                    "reward_terms": {
                        "lin_vel_tracking": 0.8,
                        "orientation": 0.4,
                    },
                    "terminations": {
                        "time_out": torch.tensor([step == 2, False, False, False]),
                        "illegal_contact": torch.tensor([False, step == 3, False, False]),
                    },
                    "foothold_stance_rho": torch.tensor(
                        [
                            [0.0, 0.0],  # env 0: slope (excluded from non-slope SFR/MSR)
                            [0.10, 0.40],  # env 1: stairs (1 safe, 1 unsafe; mean support 0.75)
                            [0.20, 0.20],  # env 2: discrete (2 safe; mean support 0.80)
                            [0.50, 0.50],  # env 3: gap (airborne -> ignored)
                        ]
                    ),
                    "pre_reset_foot_contact": torch.tensor(
                        [
                            [True, True],
                            [True, True],
                            [True, True],
                            [False, False],
                        ],
                        dtype=torch.bool,
                    ),
                    "final_obs": {
                        "terrain_type": torch.tensor([0, 1, 2, 3], dtype=torch.long),
                    },
                    "foothold_imagined_sigma_mean": 0.03,
                }
                logger.process_env_step(rewards, dones, extras)

            std_vec = torch.cat(
                [
                    torch.full((12,), 0.30),
                    torch.tensor([0.22]),
                    torch.full((8,), 0.60),
                ]
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                scalars = logger.log(
                    it=1,
                    start_it=0,
                    total_it=2,
                    collect_time=0.5,
                    learn_time=0.25,
                    loss_dict={
                        "loss_surrogate": -0.01,
                        "loss_value": 0.2,
                        "loss_entropy": 10.0,
                        "kl_mean": 0.008,
                        "loss_encoder": 0.3,
                        "loss_velocity": 0.05,
                        "loss_foothold_nll": -0.5,
                        "ppo_lr": 5e-4,
                    },
                    learning_rate=5e-4,
                    action_std=std_vec,
                    step_rewards={"locomotion": 0.5, "foothold": 0.2, "style": 0.0},
                    curriculum_stats={
                        "terrain_levels/mean": 1.5,
                        "terrain_levels/max": 3.0,
                        "terrain_levels/slope": 1.5,
                        "foothold_active": 0.0,
                    },
                )
            logger.close()

            console_out = buf.getvalue()
            self.assertIn("Learning iteration 1/2", console_out)
            self.assertIn("Steps per second:", console_out)
            self.assertIn("Collection time:", console_out)
            self.assertIn("Learning time:", console_out)
            self.assertIn("ETA:", console_out)

            # Verify structured scalar keys returned and written to TensorBoard
            expected_tags = {
                "Train/mean_reward",
                "Train/mean_reward_locomotion",
                "Train/mean_reward_foothold",
                "Train/mean_episode_length",
                "Train/step_reward_locomotion",
                "Train/step_reward_foothold",
                "Loss/surrogate",
                "Loss/value",
                "Loss/entropy",
                "Loss/kl_mean",
                "Loss/encoder",
                "Loss/velocity",
                "Loss/foothold_nll",
                "Loss/learning_rate",
                "Policy/mean_std",
                "Policy/leg_std_mean",
                "Policy/waist_std",
                "Policy/arm_std_mean",
                "Foothold/SFR_stairs",
                "Foothold/MSR_stairs",
                "Foothold/SFR_discrete",
                "Foothold/MSR_discrete",
                "Foothold/SFR_non_slope",
                "Foothold/MSR_non_slope",
                "Foothold/imagined_sigma_mean",
                "Perf/total_fps",
                "Perf/collection_time",
                "Perf/learning_time",
                "Curriculum/terrain_levels/mean",
                "Curriculum/terrain_levels/max",
                "Curriculum/terrain_levels/slope",
                "Curriculum/foothold_active",
                "Episode_Reward/lin_vel_tracking",
                "Episode_Reward/orientation",
                "Episode_Termination/time_out",
                "Episode_Termination/illegal_contact",
            }
            self.assertTrue(expected_tags.issubset(set(scalars.keys())))
            self.assertAlmostEqual(scalars["Episode_Termination/time_out"], 0.5, places=5)
            self.assertAlmostEqual(scalars["Episode_Termination/illegal_contact"], 0.5, places=5)
            self.assertAlmostEqual(scalars["Train/mean_episode_length"], 3.5, places=5)
            self.assertAlmostEqual(scalars["Policy/leg_std_mean"], 0.30, places=5)
            self.assertAlmostEqual(scalars["Policy/waist_std"], 0.22, places=5)
            self.assertAlmostEqual(scalars["Policy/arm_std_mean"], 0.60, places=5)
            self.assertAlmostEqual(scalars["Foothold/SFR_stairs"], 0.50, places=5)
            self.assertAlmostEqual(scalars["Foothold/MSR_stairs"], 0.75, places=5)
            self.assertAlmostEqual(scalars["Foothold/SFR_discrete"], 1.00, places=5)
            self.assertAlmostEqual(scalars["Foothold/MSR_discrete"], 0.80, places=5)
            self.assertAlmostEqual(scalars["Foothold/SFR_non_slope"], 0.75, places=5)
            self.assertAlmostEqual(scalars["Foothold/MSR_non_slope"], 0.775, places=5)
            self.assertAlmostEqual(scalars["Foothold/imagined_sigma_mean"], 0.03, places=5)
            self.assertNotIn("Foothold/SFR_gap", scalars)  # zero contacts -> cleanly omitted, no NaN
            self.assertNotIn("Foothold/SFR_slope", scalars)  # slope excluded from foothold safety metrics

            # Verify TensorBoard event file actually contains the tags + wall-clock curves
            ea = EventAccumulator(str(log_dir))
            ea.Reload()
            tb_tags = set(ea.Tags()["scalars"])
            self.assertTrue(expected_tags.issubset(tb_tags))
            self.assertIn("Train/mean_reward/time", tb_tags)
            self.assertIn("Train/mean_episode_length/time", tb_tags)

    def test_non_main_rank_disables_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "rank1_run"
            cfg = SsrTrainCfg(num_envs=4, num_steps_per_iter=2, log_dir=str(log_dir))
            ctx = DistContext(rank=1, local_rank=1, world_size=2, is_distributed=True, device="cpu")
            logger = SsrLogger(log_dir, cfg, None, num_envs=4, dist_ctx=ctx, device="cpu")
            logger.init_logging_writer()
            self.assertIsNone(logger.writer)
            self.assertFalse(log_dir.exists())
            logger.close()

    def test_real_ssr_env_cfg_serializes_non_empty_env_yaml(self) -> None:
        from ssr_mjlab.tasks.env_cfg import make_ssr_env_cfg

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "env_yaml_check"
            cfg = SsrTrainCfg(num_envs=4, num_steps_per_iter=2, log_dir=str(log_dir))
            env_cfg = make_ssr_env_cfg(num_envs=4, enable_depth=False, enable_dr=True)
            ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")
            logger = SsrLogger(log_dir, cfg, env_cfg, num_envs=4, dist_ctx=ctx, device="cpu")
            logger.init_logging_writer()
            logger.close()

            env_yaml = log_dir / "params" / "env.yaml"
            self.assertTrue(env_yaml.is_file())
            content = env_yaml.read_text(encoding="utf-8")
            self.assertGreater(len(content), 100)
            loaded = yaml.safe_load(content)
            self.assertIsInstance(loaded, dict)
            self.assertEqual(loaded["foot_contact_force_threshold_n"], 1.0)

    def test_logger_amp_diagnostics_and_per_terrain_style_rewards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "amp_diag_check"
            cfg = SsrTrainCfg(
                num_envs=5,
                num_steps_per_iter=2,
                max_iterations=1,
                use_amp=True,
                log_dir=str(log_dir),
                log_interval=0,
            )
            ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")
            logger = SsrLogger(log_dir, cfg, None, num_envs=5, dist_ctx=ctx, device="cpu")
            logger.init_logging_writer()

            rewards = {
                "locomotion": torch.ones(5),
                "foothold": torch.ones(5),
                "style": torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
            }
            dones = torch.tensor([True, False, False, False, False], dtype=torch.bool)
            extras = {
                "final_obs": {"terrain_type": torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)}
            }
            logger.process_env_step(rewards, dones, extras, style_weight=0.05)
            scalars = logger.log(
                it=1,
                start_it=0,
                total_it=1,
                collect_time=0.1,
                learn_time=0.1,
                loss_dict={
                    "loss_amp": 0.9,
                    "loss_amp_expert": 0.3,
                    "loss_amp_policy": 0.4,
                    "loss_amp_gp": 0.2,
                    "amp/expert_d": 0.6,
                    "amp/policy_d": -0.2,
                    "amp/expert_d_slope": 0.65,
                    "amp/w_style": 0.05,
                    "ppo_lr": 5e-4,
                },
                learning_rate=5e-4,
                action_std=torch.ones(21) * 0.5,
                step_rewards={"locomotion": 1.0, "foothold": 1.0, "style": 0.3},
                curriculum_stats={"terrain_levels/mean": 1.0},
            )
            logger.close()

            self.assertAlmostEqual(scalars["Loss/amp_expert"], 0.3, places=5)
            self.assertAlmostEqual(scalars["Loss/amp_policy"], 0.4, places=5)
            self.assertAlmostEqual(scalars["Loss/amp_gp"], 0.2, places=5)
            self.assertAlmostEqual(scalars["AMP/expert_d"], 0.6, places=5)
            self.assertAlmostEqual(scalars["AMP/policy_d"], -0.2, places=5)
            self.assertAlmostEqual(scalars["AMP/expert_d_slope"], 0.65, places=5)
            self.assertAlmostEqual(scalars["AMP/w_style"], 0.05, places=5)
            self.assertAlmostEqual(scalars["AMP/style_reward_slope"], 0.1, places=5)
            self.assertAlmostEqual(scalars["AMP/style_reward_platform"], 0.5, places=5)
            # Completed env 0 had r_l=1.0, r_f=1.0 (w_f=0.25), r_s=0.1 (style_weight=0.05) -> 1.255
            self.assertAlmostEqual(scalars["Train/mean_reward"], 1.255, places=5)


if __name__ == "__main__":
    unittest.main()
