"""Export inference-only SSR policy (EquivariantEncoder + VelocityEstimator + MoEActor) to ONNX."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import warnings

import onnx
import torch
import torch.nn as nn

from ssr_mjlab.models.encoder import EquivariantEncoder, VelocityEstimator
from ssr_mjlab.models.moe_actor import MoEActor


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
    verify: bool = True,
) -> Path:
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

    if verify:
        model = onnx.load(str(output_path))
        onnx.checker.check_model(model)
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
            test_p = torch.randn(2, history_len, 72)
            test_d = torch.randn(2, 1, 36, 36)
            test_h = torch.randn(2, 256)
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
            max_err = max(
                float((pt_act - torch.from_numpy(ort_act)).abs().max().item()),
                float((pt_h - torch.from_numpy(ort_h)).abs().max().item()),
            )
            if max_err >= 1e-4:
                raise RuntimeError(f"ONNX Runtime parity error {max_err} >= 1e-4")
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
    args = parser.parse_args()

    encoder = EquivariantEncoder(args.history_len)
    estimator = VelocityEstimator(args.history_len)
    actor = MoEActor()
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        encoder.load_state_dict(ckpt["encoder"])
        estimator.load_state_dict(ckpt["estimator"])
        actor.load_state_dict(ckpt["actor"])

    out = export_ssr_onnx(encoder, estimator, actor, args.output, history_len=args.history_len)
    print(f"[export_onnx] Exported verified ONNX policy to {out}")


if __name__ == "__main__":
    main()
