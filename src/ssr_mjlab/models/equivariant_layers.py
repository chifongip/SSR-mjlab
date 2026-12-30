"""Exact C2-equivariant Linear, MLP, GRU, and Lift/Non-Lift Conv2d layers (Appendix B.2)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ssr_mjlab.models.symmetry import mirror_image_2d


class EquivariantLinear(nn.Module):
    """Block-structured linear map W = [[A, B], [B, A]], b = [a, a] (Eq. 10)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        if in_features % 2 != 0 or out_features % 2 != 0:
            raise ValueError(
                f"EquivariantLinear requires even dims, got ({in_features}, {out_features})"
            )
        self.in_half = in_features // 2
        self.out_half = out_features // 2
        self.weight_a = nn.Parameter(torch.empty(self.out_half, self.in_half))
        self.weight_b = nn.Parameter(torch.empty(self.out_half, self.in_half))
        if bias:
            self.bias_half = nn.Parameter(torch.empty(self.out_half))
        else:
            self.register_parameter("bias_half", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Kaiming scaling calibrated to full fan_in = 2 * in_half
        bound = 1.0 / math.sqrt(2 * self.in_half)
        nn.init.uniform_(self.weight_a, -bound, bound)
        nn.init.uniform_(self.weight_b, -bound, bound)
        if self.bias_half is not None:
            nn.init.uniform_(self.bias_half, -bound, bound)

    def full_weight_and_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        top = torch.cat([self.weight_a, self.weight_b], dim=1)
        bot = torch.cat([self.weight_b, self.weight_a], dim=1)
        w = torch.cat([top, bot], dim=0)
        b = (
            torch.cat([self.bias_half, self.bias_half], dim=0)
            if self.bias_half is not None
            else None
        )
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.full_weight_and_bias()
        return F.linear(x, w, b)


class EquivariantMLP(nn.Module):
    """M_c-equivariant multi-layer perceptron composed of EquivariantLinear + elementwise nonlinearity."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...] | list[int],
        out_dim: int,
        activation_cls: type[nn.Module] = nn.ELU,
        *,
        activate_output: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(EquivariantLinear(prev, h))
            layers.append(activation_cls())
            prev = h
        layers.append(EquivariantLinear(prev, out_dim))
        if activate_output:
            layers.append(activation_cls())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EquivariantGRUCell(nn.Module):
    """M_c-equivariant GRU cell using block-structured EquivariantLinear maps (Eq. 14)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        if input_size % 2 != 0 or hidden_size % 2 != 0:
            raise ValueError("EquivariantGRUCell requires even input and hidden dimensions")
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.w_ir = EquivariantLinear(input_size, hidden_size)
        self.w_hr = EquivariantLinear(hidden_size, hidden_size)
        self.w_iz = EquivariantLinear(input_size, hidden_size)
        self.w_hz = EquivariantLinear(hidden_size, hidden_size)
        self.w_in = EquivariantLinear(input_size, hidden_size)
        self.w_hn = EquivariantLinear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        if h is None:
            h = x.new_zeros(x.shape[0], self.hidden_size, dtype=torch.float32)
        r = torch.sigmoid(self.w_ir(x) + self.w_hr(h))
        z = torch.sigmoid(self.w_iz(x) + self.w_hz(h))
        n = torch.tanh(self.w_in(x) + r * self.w_hn(h))
        return (1.0 - z) * n + z * h


class EquivariantGRU(nn.Module):
    """Single-layer M_c-equivariant GRU over single steps or sequences with optional reset masks."""

    def __init__(self, input_size: int, hidden_size: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = EquivariantGRUCell(input_size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor | None = None,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepts [B, D] or [T, B, D] inputs; returns (outputs, final_h)."""
        if x.ndim == 2:
            h = self.cell(x, h0)
            return h, h
        if x.ndim != 3:
            raise ValueError(f"Expected 2D [B, D] or 3D [T, B, D] input, got shape {x.shape}")
        t_steps, batch, in_dim = x.shape
        h = (
            x.new_zeros(batch, self.hidden_size, dtype=torch.float32)
            if h0 is None
            else h0
        )

        # Assemble C2-equivariant gate weights ONCE outside the temporal loop (exact Eq. 14 match)
        c = self.cell
        w_ir, b_ir = c.w_ir.full_weight_and_bias()
        w_iz, b_iz = c.w_iz.full_weight_and_bias()
        w_in, b_in = c.w_in.full_weight_and_bias()
        w_i = torch.cat([w_ir, w_iz, w_in], dim=0)
        b_i = (
            torch.cat([b_ir, b_iz, b_in], dim=0)
            if (b_ir is not None and b_iz is not None and b_in is not None)
            else None
        )

        w_hr, b_hr = c.w_hr.full_weight_and_bias()
        w_hz, b_hz = c.w_hz.full_weight_and_bias()
        w_hn, b_hn = c.w_hn.full_weight_and_bias()
        w_h = torch.cat([w_hr, w_hz, w_hn], dim=0)
        b_h = (
            torch.cat([b_hr, b_hz, b_hn], dim=0)
            if (b_hr is not None and b_hz is not None and b_hn is not None)
            else None
        )

        x_proj = F.linear(x.reshape(t_steps * batch, in_dim), w_i, b_i).view(
            t_steps, batch, 3 * self.hidden_size
        )
        outs = []
        for t in range(t_steps):
            xr, xz, xn = x_proj[t].chunk(3, dim=-1)
            hr, hz, hn = F.linear(h, w_h, b_h).chunk(3, dim=-1)
            r = torch.sigmoid(xr + hr)
            z = torch.sigmoid(xz + hz)
            n = torch.tanh(xn + r * hn)
            h = (1.0 - z) * n + z * h
            outs.append(h)
            if dones is not None:
                h = h * (~dones[t].bool()).unsqueeze(-1).to(h.dtype)
        return torch.stack(outs, dim=0), h


class EquivariantLiftConv2d(nn.Module):
    """Lifts 1-channel spatial image to paired left-right channels: K_l = [k_l; M_2D k_l] (Eq. 16)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        super().__init__()
        if out_channels % 2 != 0:
            raise ValueError("EquivariantLiftConv2d requires even out_channels")
        self.out_half = out_channels // 2
        self.stride = stride
        self.padding = padding
        self.weight_half = nn.Parameter(
            torch.empty(self.out_half, in_channels, kernel_size, kernel_size)
        )
        self.bias_half = nn.Parameter(torch.empty(self.out_half))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight_half, a=math.sqrt(5))
        fan_in = self.weight_half.shape[1] * self.weight_half.shape[2] * self.weight_half.shape[3]
        bound = 1.0 / math.sqrt(max(fan_in, 1))
        nn.init.uniform_(self.bias_half, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.cat([self.weight_half, mirror_image_2d(self.weight_half)], dim=0)
        b = torch.cat([self.bias_half, self.bias_half], dim=0)
        return F.conv2d(x, w, b, stride=self.stride, padding=self.padding)


class EquivariantNonLiftConv2d(nn.Module):
    """Non-lift conv preserving M_c M_2D equivariance: K_nl = [[k_a, k_b], [M_2D k_b, M_2D k_a]] (Eq. 18)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        super().__init__()
        if in_channels % 2 != 0 or out_channels % 2 != 0:
            raise ValueError("EquivariantNonLiftConv2d requires even channel counts")
        self.in_half = in_channels // 2
        self.out_half = out_channels // 2
        self.stride = stride
        self.padding = padding
        self.weight_a = nn.Parameter(
            torch.empty(self.out_half, self.in_half, kernel_size, kernel_size)
        )
        self.weight_b = nn.Parameter(
            torch.empty(self.out_half, self.in_half, kernel_size, kernel_size)
        )
        self.bias_half = nn.Parameter(torch.empty(self.out_half))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        fan_in = 2 * self.in_half * self.weight_a.shape[2] * self.weight_a.shape[3]
        weight_bound = math.sqrt(6.0 / (6.0 * max(fan_in, 1)))  # kaiming_uniform_(a=sqrt(5)) = 1/sqrt(fan_in)
        nn.init.uniform_(self.weight_a, -weight_bound, weight_bound)
        nn.init.uniform_(self.weight_b, -weight_bound, weight_bound)
        nn.init.uniform_(self.bias_half, -weight_bound, weight_bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        top = torch.cat([self.weight_a, self.weight_b], dim=1)
        bot = torch.cat(
            [mirror_image_2d(self.weight_b), mirror_image_2d(self.weight_a)], dim=1
        )
        w = torch.cat([top, bot], dim=0)
        b = torch.cat([self.bias_half, self.bias_half], dim=0)
        return F.conv2d(x, w, b, stride=self.stride, padding=self.padding)


class EquivariantCNN(nn.Module):
    """3-layer equivariant CNN mapping 36x36 depth images -> 1x1x128 with zero padding."""

    def __init__(self) -> None:
        super().__init__()
        # 36 -> (36-8)/4+1=8 -> (8-4)/2+1=3 -> (3-3)/2+1=1 (exact Lemma B.4 alignment)
        self.net = nn.Sequential(
            EquivariantLiftConv2d(1, 32, kernel_size=8, stride=4, padding=0),
            nn.ELU(),
            EquivariantNonLiftConv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ELU(),
            EquivariantNonLiftConv2d(64, 128, kernel_size=3, stride=2, padding=0),
            nn.ELU(),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        out = self.net(img)  # [B, 128, 1, 1]
        return out.flatten(start_dim=1)
