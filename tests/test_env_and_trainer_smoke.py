"""End-to-end tests for storage backward foothold labeling, SsrTrainer, DDP parity, AMP mode, and ONNX."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest

import onnx
import torch
import torch.multiprocessing as mp

from ssr_mjlab.learning import (
    RolloutStorage,
    SsrTrainCfg,
    SsrTrainer,
    resolve_checkpoint_camera_preset,
)
from ssr_mjlab.learning.distributed import (
    DistContext,
    all_reduce_grads,
    all_reduce_mean,
    broadcast_module,
    cleanup_distributed,
)
from ssr_mjlab.models.amp import make_synthetic_amp_dataset
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.tasks import SsrEnv, make_ssr_env_cfg
from ssr_mjlab.terrains import SsrTerrainCfg

# Allow importing scripts/export_onnx.py cleanly in tests
_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from export_onnx import export_ssr_onnx  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, port: int, out_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"

    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    ctx = DistContext(
        rank=rank, local_rank=0, world_size=world_size, is_distributed=True, device="cpu"
    )
    try:
        torch.manual_seed(100 + rank * 77)
        model = MoEActor()
        broadcast_module(model, ctx)
        w_after_bcast = model.gate[0].weight.detach().clone()

        # Synthetic rank-dependent loss -> all_reduce_grads must keep params identical after step
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        x = torch.full((4, 123), float(rank + 1))
        loss = model.act_inference(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        all_reduce_grads(model, ctx)
        opt.step()
        w_after_step = model.gate[0].weight.detach().clone()

        # Global mean level sync
        local_level = 1.5 if rank == 0 else 3.5
        mean_level = all_reduce_mean(local_level, ctx)
        out_queue.put((rank, w_after_bcast, w_after_step, mean_level))
    finally:
        cleanup_distributed(ctx)


def _ddp_amp_worker(rank: int, world_size: int, port: int, out_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"

    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    ctx = DistContext(
        rank=rank, local_rank=0, world_size=world_size, is_distributed=True, device="cpu"
    )
    try:
        from ssr_mjlab.models.amp import TerrainMultiDiscriminatorAMP

        torch.manual_seed(42 + rank)
        amp = TerrainMultiDiscriminatorAMP()
        broadcast_module(amp, ctx)
        ds = make_synthetic_amp_dataset(num_clips_per_terrain=2, clip_len=20, seed=0, device="cpu")
        opt = torch.optim.Adam(amp.parameters(), lr=5e-4, weight_decay=1e-4)

        # Rank 0 only sees terrains {0, 1}; Rank 1 only sees terrains {2, 3, 4} -> must NOT deadlock!
        t_ids = (
            torch.tensor([0, 0, 1, 1], dtype=torch.long)
            if rank == 0
            else torch.tensor([2, 3, 4, 4], dtype=torch.long)
        )
        policy_psi = torch.randn(len(t_ids), 315)
        expert_psi = ds.sample(t_ids)
        loss, _ = amp.compute_discriminator_loss(expert_psi, policy_psi, t_ids, gp_coef=20.0)
        opt.zero_grad()
        loss.backward()
        all_reduce_grads(amp, ctx)
        opt.step()

        weights = [d[0].weight.detach().clone() for d in amp.discriminators]
        out_queue.put((rank, weights))
    finally:
        cleanup_distributed(ctx)


def _ddp_storage_and_ckpt_worker(
    rank: int, world_size: int, port: int, ckpt_path_str: str, out_queue
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"

    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    ctx = DistContext(
        rank=rank, local_rank=0, world_size=world_size, is_distributed=True, device="cpu"
    )
    try:
        # DDP-06: global advantage normalization across ranks
        storage = RolloutStorage(num_steps=2, num_envs=2, device="cpu")
        storage.clear(torch.zeros(2, 256))
        rew_val = 0.0 if rank == 0 else 2.0
        for _ in range(2):
            storage.add(
                proprio=torch.zeros(2, 72),
                next_proprio=torch.zeros(2, 72),
                proprio_history=torch.zeros(2, 5, 72),
                depth=torch.zeros(2, 1, 36, 36),
                privileged=torch.zeros(2, 375),
                actor_obs=torch.zeros(2, 123),
                actions=torch.zeros(2, 21),
                old_log_probs=torch.zeros(2),
                old_means=torch.zeros(2, 21),
                old_stds=torch.ones(2, 21),
                values_l=torch.zeros(2),
                values_f=torch.zeros(2),
                values_s=torch.zeros(2),
                rewards_l=torch.full((2,), rew_val),
                rewards_f=torch.zeros(2),
                rewards_s=torch.zeros(2),
                dones=torch.zeros(2, dtype=torch.bool),
                time_outs=torch.zeros(2, dtype=torch.bool),
                root_pos_w=torch.zeros(2, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, 4),
                foot_sole_pos_w=torch.zeros(2, 2, 3),
                foot_contacts=torch.zeros(2, 2, dtype=torch.bool),
                amp_obs=torch.zeros(2, 315),
                terrain_types=torch.zeros(2, dtype=torch.long),
            )
        storage.compute_returns_and_advantages(
            torch.zeros(2), torch.zeros(2), torch.zeros(2),
            gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.0, w_s=0.0,
        )
        adv_mean = float(storage.advantages.mean().item())

        # DDP-02 & DDP-05: full curriculum gather + per-rank slice restore + tot_timesteps/tot_time
        cur = type(
            "MockCur",
            (),
            {
                "terrain_levels": torch.arange(rank * 4, (rank + 1) * 4, dtype=torch.long),
                "cleared_max_level": torch.tensor(
                    [rank == 1, False, rank == 0, True], dtype=torch.bool
                ),
                "foothold_active": True,
                "terrain_cols": torch.tensor([0, 1, 2, 3], dtype=torch.long),
                "terrain_types": torch.tensor([0, 0, 1, 1], dtype=torch.long),
                "num_rows": 20,
                "num_envs": 4,
                "_refresh_tile_cache": lambda self: None,
            },
        )()
        mock_cfg = type(
            "MockCfg",
            (),
            {"depth_cfg": type("MockDepth", (), {"height": 36, "width": 36})()},
        )()
        mock_env = type("MockEnv", (), {"num_envs": 4, "ssr_curriculum": cur, "cfg": mock_cfg})()
        tcfg = SsrTrainCfg(
            num_envs=4, num_steps_per_iter=2, use_amp=False, log_dir=str(Path(ckpt_path_str).parent)
        )
        trainer = SsrTrainer(mock_env, tcfg, ctx)
        ddp_cstats = trainer._gather_global_curriculum_stats(global_mean_level=3.5)
        trainer.iteration = 3
        trainer.logger.tot_timesteps = 42
        trainer.logger.tot_time = 3.5
        ckpt_path = Path(ckpt_path_str)
        trainer.save_checkpoint(ckpt_path)
        torch.distributed.barrier()

        cur.terrain_levels.zero_()
        cur.cleared_max_level.zero_()
        cur.foothold_active = False
        trainer.logger.tot_timesteps = 0
        trainer.logger.tot_time = 0.0
        trainer.load_checkpoint(ckpt_path)
        trainer.close()

        out_queue.put(
            (
                rank,
                adv_mean,
                cur.terrain_levels.tolist(),
                cur.cleared_max_level.tolist(),
                trainer.logger.tot_timesteps,
                trainer.logger.tot_time,
                ddp_cstats,
            )
        )
    finally:
        cleanup_distributed(ctx)


def _ddp_foothold_asymmetric_valid_worker(rank: int, world_size: int, port: int, out_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"

    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    ctx = DistContext(
        rank=rank, local_rank=0, world_size=world_size, is_distributed=True, device="cpu"
    )
    try:
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        torch.manual_seed(77 + rank)
        cfg = SsrTrainCfg(
            num_envs=4,
            num_steps_per_iter=4,
            num_learning_epochs=1,
            num_encoder_epochs=1,
            num_mini_batches=2,
            use_amp=False,
        )
        ppo = SsrPPO(cfg, ctx)
        for mod in (ppo.encoder, ppo.estimator, ppo.actor, ppo.critics, ppo.foothold):
            broadcast_module(mod, ctx)

        storage = RolloutStorage(num_steps=4, num_envs=4, device="cpu")
        storage.clear(torch.zeros(4, 256))
        for step in range(4):
            obs_a = torch.randn(4, 123)
            priv = torch.zeros(4, 375)
            # Rank 1 has all feet in stance (no swing frames -> foothold_valid all False);
            # Rank 0 has swing frames at steps 0..2 landing at step 3.
            if rank == 1:
                priv[:, 81:83] = 1.0
            with torch.no_grad():
                act, logp, mean = ppo.actor.act(obs_a)
                std = ppo.actor.get_std().unsqueeze(0).expand_as(mean)
                v_l, v_f, v_s = ppo.critics(priv)
            storage.add(
                proprio=torch.randn(4, 72),
                next_proprio=torch.randn(4, 72),
                proprio_history=torch.randn(4, 5, 72),
                depth=torch.rand(4, 1, 36, 36),
                privileged=priv,
                actor_obs=obs_a,
                actions=act,
                old_log_probs=logp,
                old_means=mean,
                old_stds=std,
                values_l=v_l,
                values_f=v_f,
                values_s=v_s,
                rewards_l=torch.randn(4),
                rewards_f=torch.zeros(4),
                rewards_s=torch.zeros(4),
                dones=torch.zeros(4, dtype=torch.bool),
                time_outs=torch.zeros(4, dtype=torch.bool),
                root_pos_w=torch.zeros(4, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(4, 4),
                foot_sole_pos_w=torch.full((4, 2, 3), 0.15),
                foot_contacts=torch.full((4, 2), step == 3 or rank == 1, dtype=torch.bool),
                amp_obs=torch.zeros(4, 315),
                terrain_types=torch.zeros(4, dtype=torch.long),
            )
        storage.compute_future_foothold_targets()
        assert (rank == 0 and bool(storage.foothold_valid.any().item())) or (
            rank == 1 and not bool(storage.foothold_valid.any().item())
        )
        storage.compute_returns_and_advantages(
            torch.zeros(4), torch.zeros(4), torch.zeros(4),
            gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.0, w_s=0.0,
        )
        ppo.update(storage)
        out_queue.put((rank, ppo.foothold.net[0].weight.detach().clone()))
    finally:
        cleanup_distributed(ctx)


def _ddp_kl_early_stop_worker(rank: int, world_size: int, port: int, out_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"

    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    ctx = DistContext(
        rank=rank, local_rank=0, world_size=world_size, is_distributed=True, device="cpu"
    )
    try:
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        torch.manual_seed(91 + rank)
        cfg = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=3,
            num_encoder_epochs=1,
            num_mini_batches=2,
            learning_rate=5e-4,
            desired_kl=0.01,
            kl_early_stop_factor=10.0,
            use_amp=False,
        )
        ppo = SsrPPO(cfg, ctx)
        for mod in (ppo.encoder, ppo.estimator, ppo.actor, ppo.critics, ppo.foothold):
            broadcast_module(mod, ctx)

        ppo_steps = 0
        orig_step = ppo.opt_ppo.step

        def _counting_step(*args, **kwargs):
            nonlocal ppo_steps
            ppo_steps += 1
            return orig_step(*args, **kwargs)

        ppo.opt_ppo.step = _counting_step  # type: ignore[method-assign]

        storage = RolloutStorage(num_steps=4, num_envs=8, device="cpu")
        storage.clear(torch.zeros(8, 256))
        for step in range(4):
            obs_a = torch.randn(8, 123)
            priv = torch.randn(8, 375)
            with torch.no_grad():
                act, logp, mean = ppo.actor.act(obs_a)
                std = ppo.actor.get_std().unsqueeze(0).expand_as(mean)
                v_l, v_f, v_s = ppo.critics(priv)
            # Rank 0 has zero KL; Rank 1 has large mean shift so global kl_mean > 0.10.
            shifted_mean = mean + 1.5 if rank == 1 else mean
            storage.add(
                proprio=torch.randn(8, 72),
                next_proprio=torch.randn(8, 72),
                proprio_history=torch.randn(8, 5, 72),
                depth=torch.rand(8, 1, 36, 36),
                privileged=priv,
                actor_obs=obs_a,
                actions=act,
                old_log_probs=logp,
                old_means=shifted_mean,
                old_stds=std,
                values_l=v_l,
                values_f=v_f,
                values_s=v_s,
                rewards_l=torch.randn(8),
                rewards_f=torch.zeros(8),
                rewards_s=torch.zeros(8),
                dones=torch.zeros(8, dtype=torch.bool),
                time_outs=torch.zeros(8, dtype=torch.bool),
                root_pos_w=torch.zeros(8, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(8, 4),
                foot_sole_pos_w=torch.full((8, 2, 3), 0.15),
                foot_contacts=torch.full((8, 2), step == 3, dtype=torch.bool),
                amp_obs=torch.zeros(8, 315),
                terrain_types=torch.zeros(8, dtype=torch.long),
            )
        storage.compute_future_foothold_targets()
        storage.compute_returns_and_advantages(
            torch.zeros(8), torch.zeros(8), torch.zeros(8),
            gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.0, w_s=0.0,
        )
        metrics = ppo.update(storage)
        out_queue.put(
            (
                rank,
                metrics["kl_early_stop"],
                metrics["kl_mean"],
                ppo.ppo_lr,
                ppo_steps,
                ppo.actor.experts[0][0].weight.detach().clone(),
                ppo.encoder.head_b.weight_a.detach().clone(),
            )
        )
    finally:
        cleanup_distributed(ctx)


class TestEnvAndTrainerSmoke(unittest.TestCase):
    def test_backward_future_foothold_labeling_respects_episode_boundaries(self) -> None:
        storage = RolloutStorage(num_steps=6, num_envs=1, device="cpu")
        # Trajectory:
        # t=0: swing, root=(0,0,0.68)
        # t=1: touchdown at world (0.4, -0.1, 0.0), root=(0.1, 0, 0.68) -> p* in base_0 = (0.4, -0.1)
        # t=2: terminal done=True (both feet swing at t=2) -> must NOT inherit t=3 contact!
        # t=3: new episode swing
        # t=4: touchdown at world (2.0, 0.2, 0.0), root=(2.0, 0.0, 0.68) -> base_3=(1.8,0) sees (0.2, 0.2)
        storage.root_pos_w[:, 0] = torch.tensor(
            [
                [0.0, 0.0, 0.68],
                [0.1, 0.0, 0.68],
                [0.2, 0.0, 0.68],
                [1.8, 0.0, 0.68],
                [2.0, 0.0, 0.68],
                [2.1, 0.0, 0.68],
            ]
        )
        storage.root_quat_w[:, 0, 0] = 1.0  # identity orientation
        storage.dones[2, 0] = True
        storage.foot_contacts[1, 0, 0] = True
        storage.foot_sole_pos_w[1, 0, 0] = torch.tensor([0.4, -0.1, 0.0])
        # Left foot lifts off at t=0 (c_start=1, c_after=0) and lands at t=1 at (0.5, 0.1, 0.0)
        storage.privileged[0, 0, 82] = 1.0
        storage.foot_contacts[1, 0, 1] = True
        storage.foot_sole_pos_w[1, 0, 1] = torch.tensor([0.5, 0.1, 0.0])
        storage.foot_contacts[4, 0, 1] = True
        storage.foot_sole_pos_w[4, 0, 1] = torch.tensor([2.0, 0.2, 0.0])
        # Mark stationary stance frames (c_start=1, c_after=1): right foot at t=1, left foot at t=4
        storage.privileged[1, 0, 81] = 1.0
        storage.privileged[4, 0, 82] = 1.0

        storage.compute_future_foothold_targets()

        # t=0 right foot (swing at s_0) sees t=1 right touchdown at (0.4, -0.1)
        self.assertTrue(bool(storage.foothold_valid[0, 0, 0].item()))
        self.assertTrue(
            torch.allclose(
                storage.foothold_targets[0, 0, 0], torch.tensor([0.4, -0.1]), atol=1e-5
            )
        )
        # t=0 left foot liftoff frame (c_start=1, c_after=0) MUST be supervised (aligns with rewards.py)
        self.assertTrue(bool(storage.foothold_valid[0, 0, 1].item()))
        self.assertTrue(
            torch.allclose(
                storage.foothold_targets[0, 0, 1], torch.tensor([0.5, 0.1]), atol=1e-5
            )
        )
        # Stationary stance frames (c_start=1, c_after=1) must be excluded (no stance identity copy!)
        self.assertFalse(bool(storage.foothold_valid[1, 0, 0].item()))
        self.assertFalse(bool(storage.foothold_valid[4, 0, 1].item()))
        # t=2 had done=True and no contact at t=2 -> left/right foothold_valid must be False (no leak from t=4!)
        self.assertFalse(bool(storage.foothold_valid[2, 0, 1].item()))
        self.assertFalse(bool(storage.foothold_valid[2, 0, 0].item()))
        # t=3 left foot sees t=4 touchdown (2.0, 0.2) relative to root (1.8, 0.0) = (0.2, 0.2)
        self.assertTrue(bool(storage.foothold_valid[3, 0, 1].item()))
        self.assertTrue(
            torch.allclose(
                storage.foothold_targets[3, 0, 1], torch.tensor([0.2, 0.2]), atol=1e-5
            )
        )
        # t=5 has no future contact
        self.assertFalse(bool(storage.foothold_valid[5, 0, 0].item()))

    def test_trainer_smoke_foothold_gate_checkpoint_and_amp_mode(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tcfg = SsrTerrainCfg(num_levels=4, seed=3)

            # 1) Default use_amp=False training + foothold gate activation + checkpoint resume
            env_cfg = make_ssr_env_cfg(
                num_envs=8,
                terrain_cfg=tcfg,
                enable_depth=True,
                enable_dr=True,
                use_amp=False,
                spatial_broadphase=False,
                seed=1,
            )
            env = SsrEnv(env_cfg, device=device)
            try:
                train_cfg = SsrTrainCfg(
                    num_envs=8,
                    num_steps_per_iter=6,
                    max_iterations=4,
                    num_learning_epochs=2,
                    num_mini_batches=2,
                    use_amp=False,
                    log_dir=str(tmp_dir / "run_no_amp"),
                    save_interval=2,
                )
                ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device=device)
                trainer = SsrTrainer(env, train_cfg, ctx)
                # Force initial terrain levels <= 2 first
                env.ssr_curriculum.terrain_levels.fill_(1)
                env.ssr_curriculum._refresh_tile_cache()
                hist1 = trainer.train(max_iterations=2)
                self.assertEqual(len(hist1), 2)
                self.assertFalse(env.ssr_curriculum.foothold_active)
                for m in hist1:
                    self.assertEqual(m["mean_reward_s"], 0.0)
                    for k, v in m.items():
                        self.assertTrue(torch.isfinite(torch.tensor(v)), f"{k}={v}")

                # Promote terrain level > 2 -> Foothold guidance permanently activates!
                env.ssr_curriculum.terrain_levels.fill_(3)
                env.ssr_curriculum._refresh_tile_cache()
                hist2 = trainer.train(max_iterations=2)
                self.assertTrue(env.ssr_curriculum.foothold_active)
                self.assertEqual(hist2[-1]["foothold_active"], 1.0)
                ckpt_path = tmp_dir / "run_no_amp" / "model_000004.pt"
                self.assertTrue(ckpt_path.exists())
                trainer.close()

                # Resume in fresh trainer and run 1 more iteration
                trainer2 = SsrTrainer(env, train_cfg, ctx)
                env.ssr_curriculum.foothold_active = False
                trainer2.load_checkpoint(ckpt_path)
                self.assertEqual(trainer2.iteration, 4)
                self.assertTrue(trainer2.env.ssr_curriculum.foothold_active)
                hist3 = trainer2.train(max_iterations=1)
                self.assertEqual(trainer2.iteration, 5)
                self.assertTrue(bool(hist3[-1]["foothold_active"]))

                # Export ONNX directly from trained weights
                onnx_path = tmp_dir / "policy.onnx"
                export_ssr_onnx(
                    trainer2.ppo.encoder, trainer2.ppo.estimator, trainer2.ppo.actor, onnx_path
                )
                self.assertTrue(onnx_path.exists())
                model_proto = onnx.load(str(onnx_path))
                onnx.checker.check_model(model_proto)
                trainer2.close()
            finally:
                env.close()

            # 2) AMP-enabled smoke test using synthetic dataset
            amp_env_cfg = make_ssr_env_cfg(
                num_envs=8,
                terrain_cfg=tcfg,
                enable_depth=False,
                enable_dr=False,
                use_amp=True,
                spatial_broadphase=False,
                seed=2,
            )
            amp_env = SsrEnv(amp_env_cfg, device=device)
            try:
                amp_ds = make_synthetic_amp_dataset(
                    num_clips_per_terrain=2, clip_len=20, device=device
                )
                amp_train_cfg = SsrTrainCfg(
                    num_envs=8,
                    num_steps_per_iter=6,
                    max_iterations=2,
                    num_learning_epochs=2,
                    num_mini_batches=2,
                    use_amp=True,
                    log_dir=str(tmp_dir / "run_amp"),
                    save_interval=2,
                )
                ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device=device)
                amp_trainer = SsrTrainer(amp_env, amp_train_cfg, ctx, amp_dataset=amp_ds)
                amp_hist = amp_trainer.train(max_iterations=2)
                self.assertIn("loss_amp", amp_hist[-1])
                self.assertTrue(torch.isfinite(torch.tensor(amp_hist[-1]["loss_amp"])))
                amp_trainer.close()
            finally:
                amp_env.close()

    def test_ddp_2rank_weight_and_level_sync(self) -> None:
        port = _find_free_port()
        manager = mp.Manager()
        q = manager.Queue()
        mp.spawn(_ddp_worker, args=(2, port, q), nprocs=2, join=True)
        res0 = q.get(timeout=30)
        res1 = q.get(timeout=30)
        r0, b0, s0, lvl0 = res0
        r1, b1, s1, lvl1 = res1
        self.assertTrue(torch.allclose(b0, b1, atol=1e-6))
        self.assertTrue(torch.allclose(s0, s1, atol=1e-6))
        self.assertAlmostEqual(lvl0, 2.5, delta=1e-6)
        self.assertAlmostEqual(lvl1, 2.5, delta=1e-6)

    def test_ddp_2rank_amp_missing_terrains_no_deadlock(self) -> None:
        port = _find_free_port()
        manager = mp.Manager()
        q = manager.Queue()
        mp.spawn(_ddp_amp_worker, args=(2, port, q), nprocs=2, join=True)
        _, w0 = q.get(timeout=30)
        _, w1 = q.get(timeout=30)
        for tid in range(5):
            self.assertTrue(torch.allclose(w0[tid], w1[tid], atol=1e-6), f"Disc {tid} desync")

    def test_ppo_adaptive_kl_not_crushed_by_asymmetric_actor(self) -> None:
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        cfg = SsrTrainCfg(
            num_envs=4,
            num_steps_per_iter=4,
            num_learning_epochs=2,
            num_mini_batches=2,
            learning_rate=5e-4,
            desired_kl=0.01,
            use_amp=False,
        )
        ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")
        ppo = SsrPPO(cfg, ctx)
        storage = RolloutStorage(num_steps=4, num_envs=4, device="cpu")
        h = torch.zeros(4, 256)
        storage.clear(h)
        for _ in range(4):
            obs_a = torch.randn(4, 123)
            with torch.no_grad():
                act, logp, mean = ppo.actor.act(obs_a)
                std = ppo.actor.get_std().unsqueeze(0).expand_as(mean)
                v_l, v_f, v_s = ppo.critics(torch.randn(4, 375))
            storage.add(
                proprio=torch.randn(4, 72),
                next_proprio=torch.randn(4, 72),
                proprio_history=torch.randn(4, 5, 72),
                depth=torch.rand(4, 1, 36, 36),
                privileged=torch.randn(4, 375),
                actor_obs=obs_a,
                actions=act,
                old_log_probs=logp,
                old_means=mean,
                old_stds=std,
                values_l=v_l,
                values_f=v_f,
                values_s=v_s,
                rewards_l=torch.ones(4),
                rewards_f=torch.ones(4),
                rewards_s=torch.zeros(4),
                dones=torch.zeros(4, dtype=torch.bool),
                time_outs=torch.zeros(4, dtype=torch.bool),
                root_pos_w=torch.zeros(4, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(4, 4),
                foot_sole_pos_w=torch.zeros(4, 2, 3),
                foot_contacts=torch.ones(4, 2, dtype=torch.bool),
                amp_obs=torch.zeros(4, 315),
                terrain_types=torch.zeros(4, dtype=torch.long),
            )
        storage.compute_future_foothold_targets()
        storage.compute_returns_and_advantages(
            torch.zeros(4), torch.zeros(4), torch.zeros(4),
            gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.25, w_s=0.0,
        )
        metrics = ppo.update(storage)
        # Adaptive KL on original half must NOT crush ppo_lr to min_lr=1e-5
        self.assertGreater(metrics["ppo_lr"], 1e-4)
        # Standard rsl_rl: single PPO optimizer param group tracks ppo_lr
        self.assertEqual(len(ppo.opt_ppo.param_groups), 1)
        self.assertAlmostEqual(ppo.opt_ppo.param_groups[0]["lr"], metrics["ppo_lr"], places=9)

    def test_storage_foothold_gate_and_zero_variance_guard(self) -> None:
        storage = RolloutStorage(num_steps=4, num_envs=4, device="cpu")
        storage.clear(torch.zeros(4, 256))
        for step in range(4):
            storage.add(
                proprio=torch.zeros(4, 72),
                next_proprio=torch.zeros(4, 72),
                proprio_history=torch.zeros(4, 5, 72),
                depth=torch.zeros(4, 1, 36, 36),
                privileged=torch.zeros(4, 375),
                actor_obs=torch.zeros(4, 123),
                actions=torch.zeros(4, 21),
                old_log_probs=torch.zeros(4),
                old_means=torch.zeros(4, 21),
                old_stds=torch.ones(4, 21),
                values_l=torch.zeros(4),
                values_f=torch.full((4,), 2.0) + 1e-7 * step,  # fixed point 0.02 / (1 - 0.99) = 2.0
                values_s=torch.zeros(4),
                rewards_l=torch.tensor([0.0, 1.0, 2.0, 3.0]),
                rewards_f=torch.full((4,), 0.02),
                rewards_s=torch.zeros(4),
                dones=torch.zeros(4, dtype=torch.bool),
                time_outs=torch.zeros(4, dtype=torch.bool),
                root_pos_w=torch.zeros(4, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(4, 4),
                foot_sole_pos_w=torch.zeros(4, 2, 3),
                foot_contacts=torch.ones(4, 2, dtype=torch.bool),
                amp_obs=torch.zeros(4, 315),
                terrain_types=torch.zeros(4, dtype=torch.long),
            )
        storage.compute_returns_and_advantages(
            torch.zeros(4), torch.full((4,), 2.0), torch.zeros(4),
            gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.0, w_s=0.0,
        )
        adv_wf_zero = storage.advantages.clone()

        # Constant r_f with tiny <1e-5 residual must NOT inject amplified noise even if w_f > 0
        storage.compute_returns_and_advantages(
            torch.zeros(4), torch.full((4,), 2.0), torch.zeros(4),
            gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.25, w_s=0.0,
        )
        self.assertTrue(torch.allclose(storage.advantages, adv_wf_zero, atol=1e-5))

    def test_ddp_2rank_checkpoint_curriculum_tot_steps_and_global_adv_norm(self) -> None:
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = str(Path(tmp) / "ddp_ckpt.pt")
            manager = mp.Manager()
            q = manager.Queue()
            mp.spawn(_ddp_storage_and_ckpt_worker, args=(2, port, ckpt_path, q), nprocs=2, join=True)
            res = sorted([q.get(timeout=30), q.get(timeout=30)], key=lambda x: x[0])
            (_, adv0, lvl0, clr0, ts0, tt0, cs0), (_, adv1, lvl1, clr1, ts1, tt1, cs1) = res
            self.assertLess(adv0, -0.5)
            self.assertGreater(adv1, 0.5)
            self.assertEqual(lvl0, [0, 1, 2, 3])
            self.assertEqual(lvl1, [4, 5, 6, 7])
            self.assertEqual(clr0, [False, False, True, True])
            self.assertEqual(clr1, [True, False, False, True])
            self.assertEqual(ts0, 42)
            self.assertEqual(ts1, 42)
            self.assertAlmostEqual(tt0, 3.5, delta=1e-6)
            self.assertAlmostEqual(tt1, 3.5, delta=1e-6)
            for cs in (cs0, cs1):
                self.assertAlmostEqual(cs["terrain_levels/slope_smooth"], 2.0, delta=1e-6)
                self.assertAlmostEqual(cs["terrain_levels/slope_rough"], 3.0, delta=1e-6)
                self.assertAlmostEqual(cs["terrain_levels/stairs_up"], 4.0, delta=1e-6)
                self.assertAlmostEqual(cs["terrain_levels/stairs_down"], 5.0, delta=1e-6)
                self.assertAlmostEqual(cs["terrain_levels/slope"], 2.5, delta=1e-6)
                self.assertAlmostEqual(cs["terrain_levels/stairs"], 4.5, delta=1e-6)


    def test_ppo_pure_data_aug_lr_guard_and_deterministic_actor_obs(self) -> None:
        from ssr_mjlab.learning.ppo_ssr import SsrPPO
        from ssr_mjlab.models.symmetry import mirror_action, mirror_actor_obs

        torch.manual_seed(123)
        default_cfg = SsrTrainCfg()
        self.assertEqual(default_cfg.symmetry_loss_coef, 0.0)
        self.assertAlmostEqual(default_cfg.min_lr, 1e-5, places=9)
        self.assertAlmostEqual(default_cfg.max_lr, 1e-2, places=9)
        self.assertTrue(default_cfg.use_clipped_value_loss)

        cfg = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=4,
            num_mini_batches=2,
            learning_rate=5e-4,
            desired_kl=0.01,
            use_amp=False,
        )
        ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")
        ppo = SsrPPO(cfg, ctx)

        # 1. 21-dim independent raw_std matches rsl_rl policy std parameterization
        with torch.no_grad():
            ppo.actor.raw_std.copy_(torch.linspace(-1.0, 1.0, 21))
        std_vec = ppo.actor.get_std()
        self.assertEqual(std_vec.shape, (21,))
        self.assertFalse(torch.allclose(std_vec[:6], std_vec[6:12]))

        storage = RolloutStorage(num_steps=4, num_envs=8, device="cpu")
        storage.clear(torch.zeros(8, 256))
        for _ in range(4):
            obs_a = torch.randn(8, 123)
            with torch.no_grad():
                act, logp, mean = ppo.actor.act(obs_a)
                std = ppo.actor.get_std().unsqueeze(0).expand_as(mean)
                v_l, v_f, v_s = ppo.critics(torch.randn(8, 375))
            storage.add(
                proprio=torch.randn(8, 72),
                next_proprio=torch.randn(8, 72),
                proprio_history=torch.randn(8, 5, 72),
                depth=torch.rand(8, 1, 36, 36),
                privileged=torch.randn(8, 375),
                actor_obs=obs_a,
                actions=act,
                old_log_probs=logp,
                old_means=mean,
                old_stds=std,
                values_l=v_l,
                values_f=v_f,
                values_s=v_s,
                rewards_l=torch.randn(8),
                rewards_f=torch.zeros(8),
                rewards_s=torch.zeros(8),
                dones=torch.zeros(8, dtype=torch.bool),
                time_outs=torch.zeros(8, dtype=torch.bool),
                root_pos_w=torch.zeros(8, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(8, 4),
                foot_sole_pos_w=torch.zeros(8, 2, 3),
                foot_contacts=torch.ones(8, 2, dtype=torch.bool),
                amp_obs=torch.zeros(8, 315),
                terrain_types=torch.zeros(8, dtype=torch.long),
            )
        storage.compute_future_foothold_targets()
        storage.compute_returns_and_advantages(
            torch.zeros(8), torch.zeros(8), torch.zeros(8),
            gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.0, w_s=0.0,
        )

        # 2. Pure data augmentation (symmetry_loss_coef=0.0) logs detached symmetry metrics &
        #    standard rsl_rl symmetric adaptive KL recovers cleanly after downward steps
        self.assertEqual(default_cfg.num_encoder_epochs, 1)
        m1 = ppo.update(storage)
        self.assertGreaterEqual(m1["ppo_lr"], cfg.min_lr - 1e-12)
        self.assertLessEqual(m1["ppo_lr"], cfg.max_lr + 1e-9)
        self.assertIn("loss_symmetry", m1)
        self.assertIn("policy/mirror_action_err", m1)
        self.assertIn("policy/expert_0_prob", m1)

        # Direct symmetry check of rsl_rl adaptive KL schedule (down then up, 0.0 is no-op)
        ppo.ppo_lr = 5e-4
        ppo._adjust_learning_rate(0.0)
        self.assertAlmostEqual(ppo.ppo_lr, 5e-4, places=10)
        ppo._adjust_learning_rate(0.05)  # > 2 * desired_kl -> / 1.5
        self.assertAlmostEqual(ppo.ppo_lr, 5e-4 / 1.5, places=10)
        ppo._adjust_learning_rate(0.002)  # < 0.5 * desired_kl -> * 1.5 (exact recovery)
        self.assertAlmostEqual(ppo.ppo_lr, 5e-4, places=10)
        self.assertAlmostEqual(ppo.opt_ppo.param_groups[0]["lr"], 5e-4, places=10)

        # Standard rsl_rl clipped value loss check
        v_pred = torch.tensor([2.0, -2.0])
        v_old = torch.tensor([0.0, 0.0])
        v_ret = torch.tensor([1.0, -1.0])
        l_clip = ppo._clipped_value_loss(v_pred, v_old, v_ret, clip_param=0.2)
        l_mse = torch.nn.functional.mse_loss(v_pred, v_ret)
        self.assertGreaterEqual(float(l_clip.item()), float(l_mse.item()))

        # Optional mirror loss (symmetry_loss_coef > 0) reduces asymmetric actor discrepancy
        ppo.cfg.symmetry_loss_coef = 1.0
        with torch.no_grad():
            for exp in ppo.actor.experts:
                exp[-1].weight.normal_(0.0, 0.25)
                exp[-1].bias.normal_(0.0, 0.25)
            test_obs = storage.actor_obs.reshape(-1, 123)
            # Refresh on-policy rollout stats for the perturbed actor so KL starts at 0.0
            cur_mean, _ = ppo.actor.forward_mean(test_obs)
            cur_std = ppo.actor.get_std().unsqueeze(0).expand_as(cur_mean)
            cur_logp = torch.distributions.Normal(cur_mean, cur_std).log_prob(
                storage.actions.reshape(-1, 21)
            ).sum(dim=-1)
            storage.old_means.copy_(cur_mean.view_as(storage.old_means))
            storage.old_stds.copy_(cur_std.view_as(storage.old_stds))
            storage.old_log_probs.copy_(cur_logp.view_as(storage.old_log_probs))
            err_before = float(
                (
                    ppo.actor.act_inference(mirror_actor_obs(test_obs))
                    - mirror_action(ppo.actor.act_inference(test_obs))
                )
                .abs()
                .mean()
                .item()
            )
        for _ in range(3):
            ppo.update(storage)
        with torch.no_grad():
            err_after = float(
                (
                    ppo.actor.act_inference(mirror_actor_obs(test_obs))
                    - mirror_action(ppo.actor.act_inference(test_obs))
                )
                .abs()
                .mean()
                .item()
            )
        self.assertLess(err_after, err_before)

        # 3. SsrTrainer._build_actor_obs must be deterministic by default (sample_vae=False)
        mock_cfg = type(
            "MockCfg", (), {"depth_cfg": type("MockDepth", (), {"height": 36, "width": 36})()}
        )()
        mock_cur = type(
            "MockCur",
            (),
            {
                "terrain_levels": torch.zeros(4, dtype=torch.long),
                "cleared_max_level": torch.zeros(4, dtype=torch.bool),
                "foothold_active": False,
                "terrain_types": torch.zeros(4, dtype=torch.long),
                "num_rows": 20,
                "num_envs": 4,
            },
        )()
        with tempfile.TemporaryDirectory() as tmp:
            tcfg = SsrTrainCfg(num_envs=4, num_steps_per_iter=2, log_dir=tmp)
            mock_env = type("MockEnv", (), {"num_envs": 4, "ssr_curriculum": mock_cur, "cfg": mock_cfg})()
            trainer = SsrTrainer(mock_env, tcfg, ctx)
            try:
                fake_obs = {
                    "proprio": torch.randn(4, 72),
                    "proprio_history": torch.randn(4, 5, 72),
                    "depth": torch.rand(4, 1, 36, 36),
                }
                gru_h = torch.zeros(4, 256)
                ao1, h1 = trainer._build_actor_obs(fake_obs, gru_h)
                ao2, h2 = trainer._build_actor_obs(fake_obs, gru_h)
                self.assertTrue(torch.equal(ao1, ao2))
                self.assertTrue(torch.equal(h1, h2))
            finally:
                trainer.close()

    def test_ppo_mirror_is_denominator_prevents_asymmetry_ratchet_and_per_mini_batch_kl(self) -> None:
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        torch.manual_seed(7)
        cfg = SsrTrainCfg(
            num_envs=32,
            num_steps_per_iter=8,
            num_learning_epochs=4,
            num_encoder_epochs=0,
            num_mini_batches=4,
            learning_rate=5e-4,
            desired_kl=0.01,
            symmetry_loss_coef=0.0,
            use_amp=False,
        )
        ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")
        ppo = SsrPPO(cfg, ctx)

        # Count adaptive KL adjustments: standard rsl_rl adjusts once per mini-batch
        lr_calls: list[float] = []
        orig_adj = ppo._adjust_learning_rate

        def _counting_adj(kl_val: float) -> None:
            lr_calls.append(kl_val)
            orig_adj(kl_val)

        ppo._adjust_learning_rate = _counting_adj  # type: ignore[method-assign]

        # Run 10 consecutive rollout+update iterations: exact IS denominator logp_orig.repeat(2)
        # must keep mirror_action_err bounded and self-stabilizing without an asymmetry ratchet.
        last_metrics: dict[str, float] = {}
        for _ in range(10):
            storage = RolloutStorage(num_steps=8, num_envs=32, device="cpu")
            storage.clear(torch.zeros(32, 256))
            for _ in range(8):
                obs_a = torch.randn(32, 123)
                with torch.no_grad():
                    act, logp, mean = ppo.actor.act(obs_a)
                    std = ppo.actor.get_std().unsqueeze(0).expand_as(mean)
                    v_l, v_f, v_s = ppo.critics(torch.randn(32, 375))
                rew = -(act[:, :6] ** 2).sum(-1) - (act[:, 6:12] ** 2).sum(-1)
                storage.add(
                    proprio=torch.randn(32, 72),
                    next_proprio=torch.randn(32, 72),
                    proprio_history=torch.randn(32, 5, 72),
                    depth=torch.rand(32, 1, 36, 36),
                    privileged=torch.randn(32, 375),
                    actor_obs=obs_a,
                    actions=act,
                    old_log_probs=logp,
                    old_means=mean,
                    old_stds=std,
                    values_l=v_l,
                    values_f=v_f,
                    values_s=v_s,
                    rewards_l=rew * 0.02,
                    rewards_f=torch.zeros(32),
                    rewards_s=torch.zeros(32),
                    dones=torch.zeros(32, dtype=torch.bool),
                    time_outs=torch.zeros(32, dtype=torch.bool),
                    root_pos_w=torch.zeros(32, 3),
                    root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(32, 4),
                    foot_sole_pos_w=torch.zeros(32, 2, 3),
                    foot_contacts=torch.ones(32, 2, dtype=torch.bool),
                    amp_obs=torch.zeros(32, 315),
                    terrain_types=torch.zeros(32, dtype=torch.long),
                )
            storage.compute_future_foothold_targets()
            storage.compute_returns_and_advantages(
                torch.zeros(32), torch.zeros(32), torch.zeros(32),
                gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.0, w_s=0.0,
            )
            lr_calls.clear()
            last_metrics = ppo.update(storage)
            self.assertEqual(len(lr_calls), cfg.num_learning_epochs * cfg.num_mini_batches)
            self.assertLess(abs(last_metrics["loss_surrogate"]), 1.0)
            self.assertLess(last_metrics["policy/mirror_action_err"], 0.15)

        for key in ("grad_norm_actor", "grad_norm_critic", "policy/action_mean_abs"):
            self.assertIn(key, last_metrics)
            self.assertTrue(torch.isfinite(torch.tensor(last_metrics[key])))
            self.assertGreaterEqual(last_metrics[key], 0.0)

    def test_ddp_2rank_foothold_zero_valid_swing_no_deadlock(self) -> None:
        port = _find_free_port()
        manager = mp.Manager()
        q = manager.Queue()
        mp.spawn(_ddp_foothold_asymmetric_valid_worker, args=(2, port, q), nprocs=2, join=True)
        _, w0 = q.get(timeout=30)
        _, w1 = q.get(timeout=30)
        self.assertTrue(torch.allclose(w0, w1, atol=1e-6))

    def test_contact_sensor_slimming_covers_all_colliding_bodies(self) -> None:
        import numpy as np
        from ssr_mjlab.robots.x2_ultra.config import TERMINATION_EXCLUDED_BODIES

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cfg = make_ssr_env_cfg(
            num_envs=4,
            terrain_cfg=SsrTerrainCfg(num_levels=2, seed=1),
            enable_depth=False,
            enable_dr=False,
            spatial_broadphase=False,
        )
        self.assertEqual(cfg.sim.nconmax, 64)
        self.assertEqual(cfg.sim.njmax, 400)
        env = SsrEnv(cfg, device=device)
        try:
            foot_s = env.scene["foot_contacts"]
            ill_s = env.scene["illegal_contacts"]
            self.assertEqual(foot_s.cfg.fields, ("force",))
            self.assertEqual(ill_s.cfg.fields, ("force",))
            self.assertEqual(len(foot_s._slots), 2)
            self.assertEqual(len(ill_s._slots), 17)
            self.assertEqual(int(env.sim.mj_model.nsensor), 19)

            # Every non-excluded robot body with >=1 active collision geom must be covered
            mj = env.sim.mj_model
            excluded = set(TERMINATION_EXCLUDED_BODIES)
            expected_colliding: set[str] = set()
            for bid in range(mj.nbody):
                full_name = mj.body(bid).name
                if not full_name.startswith("robot/"):
                    continue
                bname = full_name.removeprefix("robot/")
                if bname in excluded:
                    continue
                gids = np.where(mj.geom_bodyid == bid)[0]
                if any(mj.geom_contype[g] != 0 or mj.geom_conaffinity[g] != 0 for g in gids):
                    expected_colliding.add(bname)
            self.assertEqual(set(ill_s.primary_names), expected_colliding)
        finally:
            env.close()

    def test_rollout_bf16_gating_fp32_outputs_and_ppo_ratio_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for BF16 rollout precision parity test")

        from ssr_mjlab.models.symmetry import (
            mirror_action,
            mirror_actor_obs,
            mirror_privileged_state,
        )

        device = "cuda:0"
        ctx = DistContext(is_distributed=False, rank=0, local_rank=0, world_size=1, device=device)
        env_cfg = make_ssr_env_cfg(
            num_envs=8,
            terrain_cfg=SsrTerrainCfg(num_levels=2, seed=1),
            enable_depth=False,
            enable_dr=False,
            spatial_broadphase=False,
            compile_env_kernels=False,
        )
        env = SsrEnv(env_cfg, device=device)
        try:
            obs, _ = env.reset()
            gru_h = torch.zeros(8, 256, device=device)

            with tempfile.TemporaryDirectory() as tmpdir:
                # 1. Precision gating: tf32/fp32 disable BF16; bf16 enables it across BOTH eager & compiled modes
                for prec in ("fp32", "tf32"):
                    tr = SsrTrainer(
                        env,
                        SsrTrainCfg(
                            num_envs=8, num_steps_per_iter=4, max_iterations=1,
                            precision=prec, compile_models=True, log_dir=tmpdir, log_interval=0,
                        ),
                        ctx,
                    )
                    self.assertFalse(tr._use_rollout_bf16)
                    self.assertFalse(
                        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                    )
                    tr.close()

                # 2. Trained-scale cross-batch parity under bf16 (eager AND compiled)
                for comp, max_ratio_tol, max_kl_tol, max_v_tol in (
                    (False, 1e-4, 1e-8, 1e-4),
                    (True, 1e-2, 1e-5, 1e-2),
                ):
                    torch.manual_seed(11)
                    tr = SsrTrainer(
                        env,
                        SsrTrainCfg(
                            num_envs=8,
                            num_steps_per_iter=4,
                            max_iterations=1,
                            min_std=0.2,
                            init_std=0.205,
                            precision="bf16",
                            compile_models=comp,
                            log_dir=tmpdir,
                            log_interval=0,
                        ),
                        ctx,
                    )
                    self.assertTrue(tr._use_rollout_bf16)
                    self.assertFalse(
                        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                    )
                    # Scale output heads to trained magnitudes (|mean|~1.5, std=0.2, V~10.0)
                    with torch.no_grad():
                        for exp in tr.ppo.actor.experts:
                            exp[-1].weight.mul_(50.0)
                            exp[-1].bias.uniform_(-1.0, 1.0)
                        tr.ppo.actor.gate[-1].weight.mul_(20.0)
                        tr.ppo.critics.critic_locomotion[-1].bias.fill_(10.0)

                    with torch.no_grad():
                        out = tr._rollout_infer_fn(
                            obs["proprio"],
                            obs["proprio_history"],
                            obs["depth"],
                            gru_h,
                            obs["privileged"],
                        )
                        ao_helper, h_helper = tr._build_actor_obs(obs, gru_h)
                        # EquivariantGRU with h0=None inside BF16 autocast must stay FP32
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                            _, h_none, _, _ = tr.ppo.encoder.encode_step(
                                obs["proprio_history"], obs["depth"], None, sample_vae=False
                            )
                    for idx, tensor in enumerate(out):
                        self.assertEqual(
                            tensor.dtype, torch.float32, f"Rollout output {idx} not float32"
                        )
                    self.assertEqual(ao_helper.dtype, torch.float32)
                    self.assertEqual(h_helper.dtype, torch.float32)
                    self.assertEqual(h_none.dtype, torch.float32)

                    actor_obs, _, actions, old_logp, old_means, old_stds, v_l, *_ = out
                    # Cross-batch mirror-augmented PPO evaluation (batch 8 rollout vs 64 PPO aug)
                    ao_big = torch.cat([actor_obs, actor_obs.repeat(3, 1)], dim=0)
                    pr_big = torch.cat([obs["privileged"], obs["privileged"].repeat(3, 1)], dim=0)
                    ac_big = torch.cat([actions, actions.repeat(3, 1)], dim=0)
                    ao_aug = torch.cat([ao_big, mirror_actor_obs(ao_big)], dim=0)
                    pr_aug = torch.cat([pr_big, mirror_privileged_state(pr_big)], dim=0)
                    ac_aug = torch.cat([ac_big, mirror_action(ac_big)], dim=0)
                    with torch.no_grad(), torch.amp.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=True
                    ):
                        new_logp, _, new_means, new_stds, _ = tr.ppo.actor.evaluate_with_gate(
                            ao_aug, ac_aug
                        )
                        new_vl, _, _ = tr.ppo.critics(pr_aug, include_style=False)
                    self.assertEqual(new_vl.dtype, torch.float32)
                    ratio_err = float(
                        (torch.exp((new_logp[:8] - old_logp).clamp(-20.0, 20.0)) - 1.0)
                        .abs()
                        .max()
                        .item()
                    )
                    kl = float(
                        (
                            torch.log(new_stds[:8] / old_stds.clamp(min=1e-8))
                            + (old_stds.pow(2) + (old_means - new_means[:8]).pow(2))
                            / (2.0 * new_stds[:8].pow(2).clamp(min=1e-8))
                            - 0.5
                        )
                        .clamp(min=0.0)
                        .sum(dim=-1)
                        .mean()
                        .item()
                    )
                    v_err = float((v_l - new_vl[:8]).abs().max().item())
                    self.assertLess(ratio_err, max_ratio_tol)
                    self.assertLess(kl, max_kl_tol)
                    self.assertLess(v_err, max_v_tol)

                    if comp:
                        hist = tr.train(max_iterations=1)
                        self.assertEqual(len(hist), 1)
                        self.assertTrue(torch.isfinite(torch.tensor(hist[0]["loss_surrogate"])))
                    tr.close()
        finally:
            env.close()

    def test_amp_absent_terrain_no_weight_decay_in_ppo_update(self) -> None:
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        torch.manual_seed(5)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        ctx = DistContext(is_distributed=False, rank=0, local_rank=0, world_size=1, device=device)
        ds = make_synthetic_amp_dataset(num_clips_per_terrain=2, clip_len=20, seed=0, device=device)
        cfg = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=1,
            num_encoder_epochs=1,
            num_mini_batches=2,
            use_amp=True,
            amp_batch_size=32,
            amp_weight_decay=1e-4,
            precision="fp32",
            compile_models=False,
        )
        ppo = SsrPPO(cfg, ctx, amp_dataset=ds)
        assert ppo.amp is not None
        storage = RolloutStorage(4, 8, device)
        storage.clear(torch.zeros(8, 256, device=device))
        # Populate rollout with ONLY terrain ids 0..3 (terrain 4 completely absent)
        t_present = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
        for _ in range(4):
            storage.add(
                proprio=torch.randn(8, 72, device=device),
                next_proprio=torch.randn(8, 72, device=device),
                proprio_history=torch.randn(8, 5, 72, device=device),
                depth=torch.rand(8, 1, 36, 36, device=device),
                privileged=torch.randn(8, 375, device=device),
                actor_obs=torch.randn(8, 123, device=device),
                actions=torch.randn(8, 21, device=device),
                old_log_probs=torch.zeros(8, device=device),
                old_means=torch.zeros(8, 21, device=device),
                old_stds=torch.ones(8, 21, device=device),
                values_l=torch.zeros(8, device=device),
                values_f=torch.zeros(8, device=device),
                values_s=torch.zeros(8, device=device),
                rewards_l=torch.ones(8, device=device),
                rewards_f=torch.ones(8, device=device),
                rewards_s=torch.ones(8, device=device),
                dones=torch.zeros(8, dtype=torch.bool, device=device),
                time_outs=torch.zeros(8, dtype=torch.bool, device=device),
                root_pos_w=torch.zeros(8, 3, device=device),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(8, 4),
                foot_sole_pos_w=torch.zeros(8, 2, 3, device=device),
                foot_contacts=torch.ones(8, 2, dtype=torch.bool, device=device),
                amp_obs=torch.randn(8, 315, device=device),
                terrain_types=t_present,
            )
        storage.compute_returns_and_advantages(
            torch.zeros(8, device=device),
            torch.zeros(8, device=device),
            torch.zeros(8, device=device),
            gamma=0.99,
            gae_lambda=0.95,
            w_l=1.0,
            w_f=0.0,
            w_s=0.0,
            compute_style_returns=True,
        )
        # Verify compute_style_returns=True populated returns_s even when w_s=0.0
        self.assertGreater(float(storage.returns_s.abs().max().item()), 0.0)

        w0_before = ppo.amp.discriminators[0][0].weight.detach().clone()
        w4_before = ppo.amp.discriminators[4][0].weight.detach().clone()
        ppo.update(storage)
        w0_diff = float((ppo.amp.discriminators[0][0].weight - w0_before).abs().max().item())
        w4_diff = float((ppo.amp.discriminators[4][0].weight - w4_before).abs().max().item())
        self.assertGreater(w0_diff, 0.0)
        self.assertEqual(w4_diff, 0.0)

    def test_dual_clip_ppo_exact_parity_and_outlier_gradient_bound(self) -> None:
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")

        def _make_storage(
            ppo: SsrPPO, *, seed: int, outlier_delta_logp: float | None = None, all_neg_adv: bool = False
        ) -> RolloutStorage:
            torch.manual_seed(seed)
            storage = RolloutStorage(num_steps=4, num_envs=8, device="cpu")
            storage.clear(torch.zeros(8, 256))
            for step in range(4):
                obs_a = torch.randn(8, 123)
                priv = torch.randn(8, 375)
                with torch.no_grad():
                    act, logp, mean = ppo.actor.act(obs_a)
                    std = ppo.actor.get_std().unsqueeze(0).expand_as(mean)
                    v_l, v_f, v_s = ppo.critics(priv)
                storage.add(
                    proprio=torch.randn(8, 72),
                    next_proprio=torch.randn(8, 72),
                    proprio_history=torch.randn(8, 5, 72),
                    depth=torch.rand(8, 1, 36, 36),
                    privileged=priv,
                    actor_obs=obs_a,
                    actions=act,
                    old_log_probs=logp,
                    old_means=mean,
                    old_stds=std,
                    values_l=v_l,
                    values_f=v_f,
                    values_s=v_s,
                    rewards_l=torch.randn(8),
                    rewards_f=torch.zeros(8),
                    rewards_s=torch.zeros(8),
                    dones=torch.zeros(8, dtype=torch.bool),
                    time_outs=torch.zeros(8, dtype=torch.bool),
                    root_pos_w=torch.zeros(8, 3),
                    root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(8, 4),
                    foot_sole_pos_w=torch.zeros(8, 2, 3),
                    foot_contacts=torch.ones(8, 2, dtype=torch.bool),
                    amp_obs=torch.zeros(8, 315),
                    terrain_types=torch.zeros(8, dtype=torch.long),
                )
            storage.compute_future_foothold_targets()
            storage.compute_returns_and_advantages(
                torch.zeros(8), torch.zeros(8), torch.zeros(8),
                gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.0, w_s=0.0,
            )
            if all_neg_adv:
                storage.advantages.fill_(-1.0)
            if outlier_delta_logp is not None:
                # Reproduces negative-advantage extreme positive log-ratio (r = exp(+delta) >> 3.0)
                storage.old_log_probs -= outlier_delta_logp
            return storage

        # 1. Exact parity with standard PPO inside normal trust region (ratio in [0.8, 1.2])
        cfg_plain = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=2,
            num_encoder_epochs=0,
            num_mini_batches=2,
            learning_rate=1e-4,
            dual_clip_param=0.0,
            kl_early_stop_factor=0.0,
            symmetry_loss_coef=0.0,
            use_amp=False,
        )
        cfg_dual = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=2,
            num_encoder_epochs=0,
            num_mini_batches=2,
            learning_rate=1e-4,
            dual_clip_param=3.0,
            kl_early_stop_factor=0.0,
            symmetry_loss_coef=0.0,
            use_amp=False,
        )
        torch.manual_seed(17)
        ppo_plain = SsrPPO(cfg_plain, ctx)
        torch.manual_seed(17)
        ppo_dual = SsrPPO(cfg_dual, ctx)
        st_plain = _make_storage(ppo_plain, seed=31)
        st_dual = _make_storage(ppo_dual, seed=31)

        torch.manual_seed(123)
        m_plain = ppo_plain.update(st_plain)
        torch.manual_seed(123)
        m_dual = ppo_dual.update(st_dual)

        self.assertEqual(m_dual["dual_clip_frac"], 0.0)
        self.assertAlmostEqual(m_dual["loss_surrogate"], m_plain["loss_surrogate"], places=6)
        self.assertAlmostEqual(m_dual["grad_norm_actor"], m_plain["grad_norm_actor"], places=5)
        for p0, p1 in zip(ppo_plain.actor.parameters(), ppo_dual.actor.parameters(), strict=True):
            self.assertTrue(torch.allclose(p0, p1, atol=1e-6))

        # 2. Adversarial crash trigger: adv < 0, min_std (~0.20), extreme positive log-ratio
        cfg_adv_plain = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=1,
            num_encoder_epochs=0,
            num_mini_batches=1,
            learning_rate=5e-4,
            entropy_coef=0.0,
            dual_clip_param=0.0,
            kl_early_stop_factor=0.0,
            symmetry_loss_coef=0.0,
            use_amp=False,
        )
        cfg_adv_dual = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=1,
            num_encoder_epochs=0,
            num_mini_batches=1,
            learning_rate=5e-4,
            entropy_coef=0.0,
            dual_clip_param=3.0,
            kl_early_stop_factor=0.0,
            symmetry_loss_coef=0.0,
            use_amp=False,
        )
        torch.manual_seed(29)
        ppo_exploding = SsrPPO(cfg_adv_plain, ctx)
        torch.manual_seed(29)
        ppo_guarded = SsrPPO(cfg_adv_dual, ctx)
        with torch.no_grad():
            # Push std down to min_std (~0.20) matching late-stage waist/hip joints
            ppo_exploding.actor.raw_std.fill_(-10.0)
            ppo_guarded.actor.raw_std.fill_(-10.0)
        # Use delta_logp = +8.0 (strictly inside [-10, 10] clamp, r = exp(8) ~= 2,981) to
        # isolate Dual-Clip PPO (c = 3.0) from the numerical log_ratio safety clamp.
        st_exp = _make_storage(ppo_exploding, seed=41, outlier_delta_logp=8.0, all_neg_adv=True)
        st_grd = _make_storage(ppo_guarded, seed=41, outlier_delta_logp=8.0, all_neg_adv=True)

        torch.manual_seed(55)
        m_exp = ppo_exploding.update(st_exp)
        torch.manual_seed(55)
        m_grd = ppo_guarded.update(st_grd)

        # Without Dual-Clip: r = exp(8) ~= 2,981 -> unclipped negative-advantage gradient explosion
        self.assertGreater(m_exp["loss_surrogate"], 1e3)
        self.assertGreater(m_exp["grad_norm_actor"], 1e3)
        # With Dual-Clip (c=3.0): surrogate capped at -3.0 * (-1.0) = 3.0 with exact zero gradient
        self.assertAlmostEqual(m_grd["loss_surrogate"], 3.0, places=5)
        self.assertAlmostEqual(m_grd["grad_norm_actor"], 0.0, places=6)
        self.assertAlmostEqual(m_grd["dual_clip_frac"], 1.0, places=6)

    def test_kl_early_stop_circuit_breaker_and_ddp_sync(self) -> None:
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")
        cfg = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=3,
            num_encoder_epochs=0,
            num_mini_batches=2,
            learning_rate=5e-4,
            desired_kl=0.01,
            kl_early_stop_factor=10.0,
            use_amp=False,
        )

        # 1. Single-rank: NaN KL reduces LR safely, healthy batch runs all steps, KL > 0.10 aborts
        torch.manual_seed(61)
        ppo = SsrPPO(cfg, ctx)
        ppo._adjust_learning_rate(float("nan"))
        self.assertAlmostEqual(ppo.ppo_lr, 5e-4 / 1.5, places=10)
        ppo.ppo_lr = 5e-4
        for pg in ppo.opt_ppo.param_groups:
            pg["lr"] = 5e-4

        step_count = 0
        orig_step = ppo.opt_ppo.step

        def _counting_step(*args, **kwargs):
            nonlocal step_count
            step_count += 1
            return orig_step(*args, **kwargs)

        ppo.opt_ppo.step = _counting_step  # type: ignore[method-assign]

        def _build_rollout(mean_shift: float) -> RolloutStorage:
            storage = RolloutStorage(num_steps=4, num_envs=8, device="cpu")
            storage.clear(torch.zeros(8, 256))
            for _ in range(4):
                obs_a = torch.randn(8, 123)
                priv = torch.randn(8, 375)
                with torch.no_grad():
                    act, logp, mean = ppo.actor.act(obs_a)
                    std = ppo.actor.get_std().unsqueeze(0).expand_as(mean)
                    v_l, v_f, v_s = ppo.critics(priv)
                storage.add(
                    proprio=torch.randn(8, 72),
                    next_proprio=torch.randn(8, 72),
                    proprio_history=torch.randn(8, 5, 72),
                    depth=torch.rand(8, 1, 36, 36),
                    privileged=priv,
                    actor_obs=obs_a,
                    actions=act,
                    old_log_probs=logp,
                    old_means=mean + mean_shift,
                    old_stds=std,
                    values_l=v_l,
                    values_f=v_f,
                    values_s=v_s,
                    rewards_l=torch.randn(8),
                    rewards_f=torch.zeros(8),
                    rewards_s=torch.zeros(8),
                    dones=torch.zeros(8, dtype=torch.bool),
                    time_outs=torch.zeros(8, dtype=torch.bool),
                    root_pos_w=torch.zeros(8, 3),
                    root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(8, 4),
                    foot_sole_pos_w=torch.zeros(8, 2, 3),
                    foot_contacts=torch.ones(8, 2, dtype=torch.bool),
                    amp_obs=torch.zeros(8, 315),
                    terrain_types=torch.zeros(8, dtype=torch.long),
                )
            storage.compute_future_foothold_targets()
            storage.compute_returns_and_advantages(
                torch.zeros(8), torch.zeros(8), torch.zeros(8),
                gamma=0.99, gae_lambda=0.95, w_l=1.0, w_f=0.0, w_s=0.0,
            )
            return storage

        # Healthy rollout: kl_early_stop == 0.0 and executes all 3 * 2 = 6 mini-batches
        m_ok = ppo.update(_build_rollout(mean_shift=0.0))
        self.assertEqual(m_ok["kl_early_stop"], 0.0)
        self.assertEqual(step_count, cfg.num_learning_epochs * cfg.num_mini_batches)

        # High-KL rollout: kl_mean > 0.10 immediately cuts LR, sets kl_early_stop=1.0, skips update
        step_count = 0
        lr_before = ppo.ppo_lr
        m_stop = ppo.update(_build_rollout(mean_shift=1.0))
        self.assertEqual(m_stop["kl_early_stop"], 1.0)
        self.assertGreater(m_stop["kl_mean"], cfg.desired_kl * cfg.kl_early_stop_factor)
        self.assertEqual(step_count, 0)
        self.assertAlmostEqual(ppo.ppo_lr, max(cfg.min_lr, lr_before / 1.5), places=10)

        # 2. 2-rank DDP: asymmetric rank KL spike stops both ranks in lockstep without deadlock
        port = _find_free_port()
        manager = mp.Manager()
        q = manager.Queue()
        mp.spawn(_ddp_kl_early_stop_worker, args=(2, port, q), nprocs=2, join=True)
        res = [q.get(timeout=30), q.get(timeout=30)]
        res.sort(key=lambda item: item[0])
        (_, stop0, kl0, lr0, steps0, act0, enc0), (_, stop1, kl1, lr1, steps1, act1, enc1) = res
        self.assertEqual(stop0, 1.0)
        self.assertEqual(stop1, 1.0)
        self.assertEqual(steps0, 0)
        self.assertEqual(steps1, 0)
        self.assertGreater(kl0, 0.10)
        self.assertAlmostEqual(kl0, kl1, places=5)
        self.assertAlmostEqual(lr0, 5e-4 / 1.5, places=10)
        self.assertAlmostEqual(lr0, lr1, places=10)
        self.assertTrue(torch.allclose(act0, act1, atol=1e-6))
        self.assertTrue(torch.allclose(enc0, enc1, atol=1e-6))

    def test_ppo_nonfinite_gradient_skips_step_and_preserves_weights(self) -> None:
        import math
        import warnings
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")
        cfg = SsrTrainCfg(
            num_envs=8,
            num_steps_per_iter=4,
            num_learning_epochs=2,
            num_encoder_epochs=0,
            num_mini_batches=2,
            learning_rate=5e-4,
            desired_kl=0.01,
            kl_early_stop_factor=10.0,
            use_amp=False,
        )
        torch.manual_seed(73)
        ppo = SsrPPO(cfg, ctx)

        storage = RolloutStorage(num_steps=4, num_envs=8, device="cpu")
        storage.clear(torch.zeros(8, 256))
        for _ in range(4):
            obs_a = torch.randn(8, 123)
            priv = torch.randn(8, 375)
            with torch.no_grad():
                act, logp, mean = ppo.actor.act(obs_a)
                std = ppo.actor.get_std().unsqueeze(0).expand_as(mean)
                v_l, v_f, v_s = ppo.critics(priv)
            storage.add(
                proprio=torch.randn(8, 72),
                next_proprio=torch.randn(8, 72),
                proprio_history=torch.randn(8, 5, 72),
                depth=torch.rand(8, 1, 36, 36),
                privileged=priv,
                actor_obs=obs_a,
                actions=act,
                old_log_probs=logp,
                old_means=mean,
                old_stds=std,
                values_l=v_l,
                values_f=v_f,
                values_s=v_s,
                rewards_l=torch.randn(8),
                rewards_f=torch.zeros(8),
                rewards_s=torch.zeros(8),
                dones=torch.zeros(8, dtype=torch.bool),
                time_outs=torch.zeros(8, dtype=torch.bool),
                root_pos_w=torch.zeros(8, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(8, 4),
                foot_sole_pos_w=torch.zeros(8, 2, 3),
                foot_contacts=torch.ones(8, 2, dtype=torch.bool),
                amp_obs=torch.zeros(8, 315),
                terrain_types=torch.zeros(8, dtype=torch.long),
            )
        storage.compute_future_foothold_targets()
        storage.compute_returns_and_advantages(
            torch.zeros(8),
            torch.zeros(8),
            torch.zeros(8),
            gamma=0.99,
            gae_lambda=0.95,
            w_l=1.0,
            w_f=0.0,
            w_s=0.0,
        )

        step_count = 0
        orig_step = ppo.opt_ppo.step

        def _counting_step(*args, **kwargs):
            nonlocal step_count
            step_count += 1
            return orig_step(*args, **kwargs)

        ppo.opt_ppo.step = _counting_step  # type: ignore[method-assign]

        # 1. Inject +Inf into actor grad on mini-batch 0 only (clip_grad_norm_ turns Inf*0 -> NaN):
        #    must skip that mini-batch, keep all weights & logged metrics finite, and run the other 3.
        bwd_calls = 0

        def _inject_inf_once(grad: torch.Tensor) -> torch.Tensor:
            nonlocal bwd_calls
            bwd_calls += 1
            if bwd_calls == 1:
                bad = grad.clone()
                bad.view(-1)[0] = float("inf")
                return bad
            return grad

        h_actor = ppo.actor.experts[0][0].weight.register_hook(_inject_inf_once)
        try:
            with warnings.catch_warnings(record=True) as caught_actor:
                warnings.simplefilter("always")
                m_actor = ppo.update(storage)
        finally:
            h_actor.remove()

        self.assertEqual(step_count, cfg.num_learning_epochs * cfg.num_mini_batches - 1)
        self.assertTrue(any("Non-finite PPO gradient" in str(w.message) for w in caught_actor))
        self.assertTrue(math.isfinite(m_actor["grad_norm_actor"]))
        self.assertTrue(math.isfinite(m_actor["grad_norm_critic"]))
        for p in list(ppo.actor.parameters()) + list(ppo.critics.parameters()):
            self.assertTrue(torch.isfinite(p).all())

        # 2. Inject NaN into critic grad on every mini-batch: must skip all steps, preserve weights,
        #    and clear stale NaN gradients.
        step_count = 0
        actor_snap = [p.detach().clone() for p in ppo.actor.parameters()]
        critic_snap = [p.detach().clone() for p in ppo.critics.parameters()]

        def _inject_nan(grad: torch.Tensor) -> torch.Tensor:
            bad = grad.clone()
            bad.view(-1)[0] = float("nan")
            return bad

        h_critic = ppo.critics.critic_locomotion[0].weight.register_hook(_inject_nan)
        try:
            with warnings.catch_warnings(record=True) as caught_critic:
                warnings.simplefilter("always")
                m_critic = ppo.update(storage)
        finally:
            h_critic.remove()

        self.assertEqual(step_count, 0)
        self.assertTrue(any("Non-finite PPO gradient" in str(w.message) for w in caught_critic))
        self.assertEqual(m_critic["grad_norm_actor"], 0.0)
        self.assertEqual(m_critic["grad_norm_critic"], 0.0)
        for p, ref in zip(ppo.actor.parameters(), actor_snap, strict=True):
            self.assertTrue(torch.equal(p.detach(), ref))
            self.assertIsNone(p.grad)
        for p, ref in zip(ppo.critics.parameters(), critic_snap, strict=True):
            self.assertTrue(torch.equal(p.detach(), ref))
            self.assertIsNone(p.grad)

    def test_actor_weight_decay_param_groups_and_resume_compat(self) -> None:
        import warnings
        from ssr_mjlab.learning.ppo_ssr import SsrPPO

        ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device="cpu")

        # 1. Negative weight decay rejected
        with self.assertRaises(ValueError):
            SsrPPO(SsrTrainCfg(actor_weight_decay=-1e-4), ctx)

        # 2. Default actor_weight_decay=0.0 uses single-group pure Adam (Table 9)
        ppo_default = SsrPPO(SsrTrainCfg(), ctx)
        self.assertEqual(ppo_default.cfg.actor_weight_decay, 0.0)
        self.assertIs(type(ppo_default.opt_ppo), torch.optim.Adam)
        self.assertEqual(len(ppo_default.opt_ppo.param_groups), 1)

        # 3. actor_weight_decay > 0 uses 2-group decoupled AdamW: ONLY MoEActor 2D weights decay
        lr = 1e-2
        wd = 1e-1  # Exaggerated for exact numerical shrinkage assertion on zero-grad step
        ppo_wd = SsrPPO(SsrTrainCfg(learning_rate=lr, actor_weight_decay=wd), ctx)
        self.assertIs(type(ppo_wd.opt_ppo), torch.optim.AdamW)
        self.assertEqual(len(ppo_wd.opt_ppo.param_groups), 2)
        g_decay, g_no_decay = ppo_wd.opt_ppo.param_groups
        self.assertAlmostEqual(g_decay["weight_decay"], wd, places=10)
        self.assertEqual(g_no_decay["weight_decay"], 0.0)

        decay_ids = {id(p) for p in g_decay["params"]}
        no_decay_ids = {id(p) for p in g_no_decay["params"]}
        self.assertTrue(all(p.ndim >= 2 for p in g_decay["params"]))
        self.assertIn(id(ppo_wd.actor.raw_std), no_decay_ids)
        self.assertNotIn(id(ppo_wd.actor.raw_std), decay_ids)
        for p in ppo_wd.critics.parameters():
            self.assertIn(id(p), no_decay_ids)
            self.assertNotIn(id(p), decay_ids)
        for p in ppo_wd.actor.parameters():
            if p.ndim < 2:
                self.assertIn(id(p), no_decay_ids)
            else:
                self.assertIn(id(p), decay_ids)

        # Zero-grad step: MoEActor 2D weights shrink by exact (1 - lr * wd), raw_std/bias/critics unchanged
        w_before = ppo_wd.actor.experts[0][0].weight.detach().clone()
        b_before = ppo_wd.actor.experts[0][0].bias.detach().clone()
        std_before = ppo_wd.actor.raw_std.detach().clone()
        crt_before = ppo_wd.critics.critic_locomotion[0].weight.detach().clone()
        for p in list(ppo_wd.actor.parameters()) + list(ppo_wd.critics.parameters()):
            p.grad = torch.zeros_like(p)
        ppo_wd.opt_ppo.step()
        self.assertTrue(
            torch.allclose(
                ppo_wd.actor.experts[0][0].weight.detach(),
                w_before * (1.0 - lr * wd),
                atol=1e-6,
            )
        )
        self.assertTrue(torch.equal(ppo_wd.actor.experts[0][0].bias.detach(), b_before))
        self.assertTrue(torch.equal(ppo_wd.actor.raw_std.detach(), std_before))
        self.assertTrue(
            torch.equal(ppo_wd.critics.critic_locomotion[0].weight.detach(), crt_before)
        )

        # 4. Cross-mode checkpoint resume (1-group Adam <-> 2-group AdamW) & weight_decay override
        mock_cfg = type(
            "MockCfg", (), {"depth_cfg": type("MockDepth", (), {"height": 36, "width": 36})()}
        )()

        def _make_mock_env():
            mock_cur = type(
                "MockCur",
                (),
                {
                    "terrain_levels": torch.zeros(4, dtype=torch.long),
                    "cleared_max_level": torch.zeros(4, dtype=torch.bool),
                    "foothold_active": False,
                    "terrain_types": torch.zeros(4, dtype=torch.long),
                    "num_rows": 20,
                    "num_envs": 4,
                    "_refresh_tile_cache": lambda self: None,
                },
            )()
            return type(
                "MockEnv", (), {"num_envs": 4, "ssr_curriculum": mock_cur, "cfg": mock_cfg}
            )()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_adam = tmp_dir / "adam.pt"
            ckpt_adamw = tmp_dir / "adamw.pt"

            # Save legacy 1-group Adam checkpoint with non-default ppo_lr
            t_adam = SsrTrainer(
                _make_mock_env(),
                SsrTrainCfg(num_envs=4, num_steps_per_iter=2, actor_weight_decay=0.0, log_dir=str(tmp_dir / "r0")),
                ctx,
            )
            t_adam.iteration = 5
            t_adam.ppo.ppo_lr = 1.25e-4
            w_saved = t_adam.ppo.actor.experts[0][0].weight.detach().clone()
            t_adam.save_checkpoint(ckpt_adam)
            t_adam.close()

            # Load 1-group Adam checkpoint into 2-group AdamW trainer (wd=1e-3): must warn cleanly, preserve weights & ppo_lr
            t_wd1 = SsrTrainer(
                _make_mock_env(),
                SsrTrainCfg(num_envs=4, num_steps_per_iter=2, actor_weight_decay=1e-3, log_dir=str(tmp_dir / "r1")),
                ctx,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t_wd1.load_checkpoint(ckpt_adam)
            self.assertTrue(any("param group" in str(w.message) for w in caught))
            self.assertEqual(t_wd1.iteration, 5)
            self.assertAlmostEqual(t_wd1.ppo.ppo_lr, 1.25e-4, places=10)
            self.assertTrue(torch.equal(t_wd1.ppo.actor.experts[0][0].weight.detach(), w_saved))
            for pg in t_wd1.ppo.opt_ppo.param_groups:
                self.assertAlmostEqual(pg["lr"], 1.25e-4, places=10)
            t_wd1.save_checkpoint(ckpt_adamw)
            t_wd1.close()

            # Load 2-group AdamW (wd=1e-3) checkpoint into 2-group AdamW (wd=1e-2): new wd must take effect
            t_wd2 = SsrTrainer(
                _make_mock_env(),
                SsrTrainCfg(num_envs=4, num_steps_per_iter=2, actor_weight_decay=1e-2, log_dir=str(tmp_dir / "r2")),
                ctx,
            )
            t_wd2.load_checkpoint(ckpt_adamw)
            self.assertAlmostEqual(t_wd2.ppo.opt_ppo.param_groups[0]["weight_decay"], 1e-2, places=10)
            self.assertEqual(t_wd2.ppo.opt_ppo.param_groups[1]["weight_decay"], 0.0)
            t_wd2.close()

            # Load 2-group AdamW checkpoint back into 1-group Adam (wd=0.0): must succeed cleanly
            t_back = SsrTrainer(
                _make_mock_env(),
                SsrTrainCfg(num_envs=4, num_steps_per_iter=2, actor_weight_decay=0.0, log_dir=str(tmp_dir / "r3")),
                ctx,
            )
            with warnings.catch_warnings(record=True) as caught_back:
                warnings.simplefilter("always")
                t_back.load_checkpoint(ckpt_adamw)
            self.assertTrue(any("param group" in str(w.message) for w in caught_back))
            self.assertTrue(torch.equal(t_back.ppo.actor.experts[0][0].weight.detach(), w_saved))
            t_back.close()

    def test_head_camera_checkpoint_metadata_and_mismatch_guard(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.assertEqual(resolve_checkpoint_camera_preset(None, None), "waist")
        self.assertEqual(resolve_checkpoint_camera_preset(None, "head"), "head")
        self.assertEqual(resolve_checkpoint_camera_preset({}, None), "waist")
        with self.assertRaises(ValueError):
            resolve_checkpoint_camera_preset({"camera_preset": "head"}, "waist")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tcfg = SsrTerrainCfg(num_levels=4, seed=7)
            ctx = DistContext(rank=0, local_rank=0, world_size=1, is_distributed=False, device=device)

            head_env = SsrEnv(
                make_ssr_env_cfg(
                    num_envs=4,
                    terrain_cfg=tcfg,
                    camera_preset="head",
                    enable_depth=True,
                    enable_dr=True,
                    use_amp=False,
                    spatial_broadphase=False,
                    seed=7,
                ),
                device=device,
            )
            ckpt_path = tmp_dir / "head_run" / "model_000001.pt"
            onnx_path = tmp_dir / "head_policy.onnx"
            try:
                self.assertEqual(head_env.cfg.camera_preset, "head")
                self.assertEqual(head_env.cfg.depth_cfg.parent_body, "head_pitch_link")
                self.assertEqual(head_env.cfg.depth_cfg.delay_steps_range, (0, 2))
                train_cfg = SsrTrainCfg(
                    num_envs=4,
                    num_steps_per_iter=4,
                    max_iterations=1,
                    num_learning_epochs=1,
                    num_mini_batches=2,
                    camera_preset="head",
                    log_dir=str(tmp_dir / "head_run"),
                    save_interval=1,
                )
                trainer = SsrTrainer(head_env, train_cfg, ctx)
                trainer.train(max_iterations=1)
                self.assertTrue(ckpt_path.exists())
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                self.assertEqual(ckpt["camera_preset"], "head")
                self.assertEqual(resolve_checkpoint_camera_preset(ckpt, None), "head")

                export_ssr_onnx(
                    trainer.ppo.encoder,
                    trainer.ppo.estimator,
                    trainer.ppo.actor,
                    onnx_path,
                    camera_preset="head",
                )
                model_proto = onnx.load(str(onnx_path))
                meta = {p.key: p.value for p in model_proto.metadata_props}
                self.assertEqual(meta.get("camera_preset"), "head")
                trainer.close()
            finally:
                head_env.close()

            # Loading a head checkpoint into a waist trainer must raise ValueError
            waist_env = SsrEnv(
                make_ssr_env_cfg(
                    num_envs=4,
                    terrain_cfg=tcfg,
                    camera_preset="waist",
                    enable_depth=False,
                    enable_dr=False,
                    use_amp=False,
                    spatial_broadphase=False,
                    seed=7,
                ),
                device=device,
            )
            try:
                waist_trainer = SsrTrainer(
                    waist_env,
                    SsrTrainCfg(
                        num_envs=4,
                        num_steps_per_iter=4,
                        max_iterations=1,
                        log_dir=str(tmp_dir / "waist_run"),
                    ),
                    ctx,
                )
                with self.assertRaises(ValueError):
                    waist_trainer.load_checkpoint(ckpt_path)
                waist_trainer.close()
            finally:
                waist_env.close()


if __name__ == "__main__":
    unittest.main()
