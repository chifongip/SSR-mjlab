"""Export inference-only SSR policy (EquivariantEncoder + VelocityEstimator + MoEActor) to ONNX."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import warnings

import onnx
import torch
import torch.nn as nn

from ssr_mjlab.learning import resolve_checkpoint_camera_preset
from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.moe_actor import MoEActor
from ssr_mjlab.robots.x2_ultra.config import (
    CAMERA_PRESETS,
    DEFAULT_CAMERA_PRESET,
    get_camera_mount,
)


class SsrOnnxPolicy(nn.Module):
    """Deterministic deployment wrapper matching SSR Appendix D 50 Hz ONNX pipeline."""

    def __init__(
        self,
        encoder: EquivariantEncoder,
        estimator: VelocityEstimator,
        actor: MoEActor,
    ):
        super().__init__()
        self.encoder = encoder
        self.estimator = estimator
        self.actor = actor

    def forward(
        self,
        proprio_history: torch.Tensor,  # [B, 5, 72]
        depth: torch.Tensor,  # [B, 1, 36, 36]
        gru_h_in: torch.Tensor,  # [B, 256]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_hat, gru_h_out, _, _ = self.encoder.encode_step(
            proprio_history, depth, gru_h_in, sample_vae=False
        )
        v_hat = self.estimator(proprio_history)
        actor_obs = torch.cat([proprio_history[:, -1, :], v_hat, z_hat], dim=-1)
        action_mean = self.actor.act_inference(actor_obs)
        return action_mean, gru_h_out


def export_ssr_onnx(
    encoder: EquivariantEncoder,
    estimator: VelocityEstimator,
    actor: MoEActor,
    output_path: Path,
    *,
    history_len: int = 5,
    camera_preset: str = DEFAULT_CAMERA_PRESET,
    verify: bool = True,
) -> Path:
    canonical_cam = str(get_camera_mount(camera_preset)["preset"])
    policy = SsrOnnxPolicy(
        copy.deepcopy(encoder).cpu().eval(),
        copy.deepcopy(estimator).cpu().eval(),
        copy.deepcopy(actor).cpu().eval(),
    )
    dummy_p = torch.zeros(1, history_len, 72, dtype=torch.float32)
    dummy_d = torch.zeros(1, 1, 36, 36, dtype=torch.float32)
    dummy_h = torch.zeros(1, 256, dtype=torch.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        policy,
        (dummy_p, dummy_d, dummy_h),
        str(output_path),
        input_names=["proprio_history", "depth", "gru_h_in"],
        output_names=["action_mean", "gru_h_out"],
        dynamic_axes={
            "proprio_history": {0: "batch"},
            "depth": {0: "batch"},
            "gru_h_in": {0: "batch"},
            "action_mean": {0: "batch"},
            "gru_h_out": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    model = onnx.load(str(output_path))
    for prop in list(model.metadata_props):
        if prop.key == "camera_preset":
            model.metadata_props.remove(prop)
    meta = model.metadata_props.add()
    meta.key = "camera_preset"
    meta.value = canonical_cam
    onnx.save(model, str(output_path))

    if verify:
        onnx.checker.check_model(model)
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
            rng = torch.Generator().manual_seed(0)
            test_p = torch.clamp(
                torch.randn(2, history_len, 72, generator=rng), -5.0, 5.0
            )
            test_d = torch.rand(2, 1, 36, 36, generator=rng)
            test_h = torch.randn(2, 256, generator=rng)
            with torch.no_grad():
                pt_act, pt_h = policy(test_p, test_d, test_h)
            ort_act, ort_h = sess.run(
                None,
                {
                    "proprio_history": test_p.numpy(),
                    "depth": test_d.numpy(),
                    "gru_h_in": test_h.numpy(),
                },
            )
            for name, pt_t, ort_arr in (
                ("action_mean", pt_act, ort_act),
                ("gru_h_out", pt_h, ort_h),
            ):
                ort_t = torch.from_numpy(ort_arr)
                if not torch.allclose(pt_t, ort_t, rtol=1e-4, atol=1e-4):
                    abs_err = float((pt_t - ort_t).abs().max().item())
                    rel_err = float(
                        ((pt_t - ort_t).abs() / pt_t.abs().clamp(min=1e-8)).max().item()
                    )
                    raise RuntimeError(
                        f"ONNX Runtime parity error on {name}: "
                        f"max_abs={abs_err:.3e}, max_rel={rel_err:.3e} "
                        "(rtol=1e-4, atol=1e-4)"
                    )
        except ImportError:
            msg = (
                "onnxruntime is not installed; ONNX numerical parity check was NOT verified "
                "(ran onnx.checker.check_model only)."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            print(f"[export_onnx] WARNING: {msg}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SSR checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Trained .pt checkpoint.")
    parser.add_argument("--output", type=Path, default=Path("runs/ssr_x2_ultra/policy.onnx"))
    parser.add_argument("--history-len", type=int, default=5)
    parser.add_argument(
        "--camera",
        choices=CAMERA_PRESETS,
        default=None,
        help="Camera preset metadata to embed (auto-resolved from checkpoint when omitted).",
    )
    args = parser.parse_args()

    encoder = EquivariantEncoder(args.history_len)
    estimator = VelocityEstimator(args.history_len)
    actor = MoEActor()
    ckpt = (
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if args.checkpoint is not None
        else None
    )
    camera_preset = resolve_checkpoint_camera_preset(ckpt, args.camera)
    if ckpt is not None:
        encoder.load_state_dict(ckpt["encoder"])
        estimator.load_state_dict(ckpt["estimator"])
        actor.load_state_dict(ckpt["actor"])

    out = export_ssr_onnx(
        encoder,
        estimator,
        actor,
        args.output,
        history_len=args.history_len,
        camera_preset=camera_preset,
    )
    print(f"[export_onnx] Exported verified ONNX policy (camera={camera_preset}) to {out}")


if __name__ == "__main__":
    main()
