"""RWFD-YOLO: Reliability-Guided Wavelet Frequency-Spatial Decoupled modules for RGB-IR detection.

Implements three tightly coupled modules designed for weakly-aligned, degradation-aware
real-time remote sensing RGB-IR object detection (OBB and HBB):

- M1 (`IRGaussianPinwheelAdapter`, `RGBFrequencyEdgeAdapter`):
  Lightweight, pretrained-weight-friendly modality-asymmetric residual adapters capturing
  infrared 2D Gaussian thermal patterns and RGB high-frequency texture/edge priors.
- M2 (`ReliabilityGuidedWaveletFusion`, RG-WAF):
  Closed-loop frequency-spatial fusion:
    1) Lossless 2D Haar DWT decomposition into low-frequency (LL) and high-frequency (LH/HL/HH).
    2) Local spatial reliability gating (W_rgb, W_ir) BEFORE alignment to suppress degraded regions.
    3) Reliability-anchored low-frequency offset estimation shared to warp BOTH low- and
       high-frequency sub-bands synchronously (eliminating high-frequency edge ghosting).
    4) Scale-adaptive low-frequency complementary interaction (lightweight global context at
       P4/P5, fast local refinement at P3) + reliability-gated high-frequency denoising + IDWT.
- M3 (`HFGuidedUpsample` + training-only `ReliabilityWeightedMonoAuxLoss` inside
  `RGBIRDualBackboneRWFD`):
  Uses M2's aligned & denoised high-frequency sub-bands to drive exact inverse-wavelet
  detail-preserving upsampling in the Neck, paired with zero-inference-overhead reliability-
  weighted online mono-modal self-distillation to prevent fusion degradation.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import RGBIRDualBackbone
from .conv import Conv


class HaarDWT2d(nn.Module):
    """Parameter-free, zero-conv 2D Haar Discrete Wavelet Transform (pure PyTorch, AMP/ONNX safe)."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decompose (B, C, H, W) into LL (B, C, H', W') and HF (B, 3C, H', W')."""
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (-x00 - x01 + x10 + x11)
        hl = 0.5 * (-x00 + x01 - x10 + x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        hf = torch.stack((lh, hl, hh), dim=2).reshape(b, 3 * c, ll.shape[2], ll.shape[3])
        return ll, hf


class HaarIDWT2d(nn.Module):
    """Parameter-free, zero-conv 2D Inverse Haar DWT via pixel_shuffle (exact inverse of HaarDWT2d)."""

    def forward(
        self,
        ll: torch.Tensor | None,
        hf: torch.Tensor,
        target_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Reconstruct (B, C, 2H', 2W') from LL (or zeros if None) and HF (B, 3C, H', W')."""
        b, three_c, h2, w2 = hf.shape
        c = three_c // 3
        hf_split = hf.view(b, c, 3, h2, w2)
        lh = hf_split[:, :, 0]
        hl = hf_split[:, :, 1]
        hh = hf_split[:, :, 2]

        if ll is None:
            x00 = 0.5 * (-lh - hl + hh)
            x01 = 0.5 * (-lh + hl - hh)
            x10 = 0.5 * (lh - hl - hh)
            x11 = 0.5 * (lh + hl + hh)
        else:
            x00 = 0.5 * (ll - lh - hl + hh)
            x01 = 0.5 * (ll - lh + hl - hh)
            x10 = 0.5 * (ll + lh - hl - hh)
            x11 = 0.5 * (ll + lh + hl + hh)

        out = F.pixel_shuffle(torch.stack((x00, x01, x10, x11), dim=2).reshape(b, 4 * c, h2, w2), 2)
        if target_size is not None:
            th, tw = target_size
            if out.shape[-2] != th or out.shape[-1] != tw:
                out = out[..., :th, :tw]
        return out


# =============================================================================
# M1: Lightweight Pretrained-Friendly Asymmetric Modality Adapters
# =============================================================================

class IRGaussianPinwheelAdapter(nn.Module):
    """M1 (IR branch): Lightweight 4-way asymmetric pinwheel depthwise residual adapter.

    Aligned with the 2D Gaussian radial intensity profile of infrared small targets while
    preserving full compatibility with standard pretrained YOLOv8 backbone weights.
    """

    def __init__(self, channels: int, k: int = 3, init_scale: float = 0.1):
        super().__init__()
        self.channels = channels
        pad = k // 2
        # Four asymmetric directional depthwise branches mimicking a pinwheel receptive field
        self.dw_h = nn.Conv2d(channels, channels, (1, k), 1, (0, pad), groups=channels, bias=False)
        self.dw_v = nn.Conv2d(channels, channels, (k, 1), 1, (pad, 0), groups=channels, bias=False)
        self.dw_d1 = nn.Conv2d(channels, channels, (1, k + 2), 1, (0, pad + 1), groups=channels, bias=False)
        self.dw_d2 = nn.Conv2d(channels, channels, (k + 2, 1), 1, (pad + 1, 0), groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.pw = Conv(channels, channels, 1, 1, act=False)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pinwheel = 0.25 * (self.dw_h(x) + self.dw_v(x) + self.dw_d1(x) + self.dw_d2(x))
        delta = self.pw(self.act(self.bn(pinwheel)))
        return x + self.gamma * delta


class RGBFrequencyEdgeAdapter(nn.Module):
    """M1 (RGB branch): Lightweight Haar high-frequency edge/texture residual adapter.

    Explicitly enhances fine RGB reflectance edges via DWT high-frequency gating without
    replacing backbone convolutions or breaking pretrained weights.
    """

    def __init__(self, channels: int, init_scale: float = 0.1):
        super().__init__()
        self.channels = channels
        self.dwt = HaarDWT2d()
        self.idwt = HaarIDWT2d()
        self.hf_dw = nn.Conv2d(3 * channels, 3 * channels, 3, 1, 1, groups=3 * channels, bias=False)
        self.hf_bn = nn.BatchNorm2d(3 * channels)
        self.hf_act = nn.SiLU(inplace=True)
        # Channel attention over reconstructed high-frequency detail
        hidden = max(channels // 4, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_size = (x.shape[-2], x.shape[-1])
        _, hf = self.dwt(x)
        hf_enh = self.hf_act(self.hf_bn(self.hf_dw(hf)))
        edge = self.idwt(None, hf_enh, target_size=target_size)
        edge = edge * self.se(edge)
        return x + self.gamma * edge


# =============================================================================
# M2: Reliability-Guided Wavelet Alignment & Fusion (RG-WAF)
# =============================================================================

class LightweightLinearCrossAttention(nn.Module):
    """O(N) pooled/linear global cross-modal context interaction for P4/P5 low-frequency sub-bands."""

    def __init__(self, channels: int, num_heads: int = 4, pool_size: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = max(channels // num_heads, 8)
        inner_dim = self.num_heads * self.head_dim
        self.pool_size = pool_size
        self.norm_q = nn.BatchNorm2d(channels)
        self.norm_kv = nn.BatchNorm2d(channels)
        self.q_proj = nn.Conv2d(channels, inner_dim, 1, bias=False)
        self.k_proj = nn.Conv2d(channels, inner_dim, 1, bias=False)
        self.v_proj = nn.Conv2d(channels, inner_dim, 1, bias=False)
        self.out_proj = Conv(inner_dim, channels, 1, 1, act=False)
        self.scale = self.head_dim ** -0.5

    def forward(self, q_feat: torch.Tensor, kv_feat: torch.Tensor) -> torch.Tensor:
        b, _, h, w = q_feat.shape
        q_in = self.norm_q(q_feat)
        kv_in = self.norm_kv(kv_feat)

        # Adaptive pooling bounds key/value tokens to pool_size^2 -> O(HW * K^2) linear complexity
        ph, pw = min(h, self.pool_size), min(w, self.pool_size)
        kv_pooled = F.adaptive_avg_pool2d(kv_in, (ph, pw))

        q = self.q_proj(q_in).view(b, self.num_heads, self.head_dim, h * w).transpose(-2, -1)  # (B, H, HW, D)
        k = self.k_proj(kv_pooled).view(b, self.num_heads, self.head_dim, ph * pw)  # (B, H, D, M)
        v = self.v_proj(kv_pooled).view(b, self.num_heads, self.head_dim, ph * pw).transpose(-2, -1)  # (B, H, M, D)

        attn = torch.matmul(q, k) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)  # (B, H, HW, D)
        out = out.transpose(-2, -1).contiguous().view(b, self.num_heads * self.head_dim, h, w)
        return q_feat + self.out_proj(out)


class ReliabilityGuidedWaveletFusion(nn.Module):
    """M2 (RG-WAF): Reliability-Guided Wavelet Frequency-Spatial Alignment and Fusion.

    Closed-loop design:
      1) 2D Haar DWT splits RGB and IR into low-frequency (LL) and high-frequency (LH/HL/HH).
      2) Local reliability estimator predicts spatial quality weights (W_rgb, W_ir) FIRST.
      3) Reliability-anchored low-frequency offset estimation predicts smooth flow fields
         (delta_rgb, delta_ir) that synchronously align BOTH low- and high-frequency sub-bands.
      4) Low-frequency complementary fusion (local DW at P3; global linear context at P4/P5)
         + reliability-gated high-frequency denoising -> IDWT reconstruction.
      Also returns aligned & denoised HF sub-bands for M3 (`HFGuidedUpsample`).
    """

    def __init__(
        self,
        channels: int,
        use_reliability: bool = True,
        use_align: bool = True,
        align_hf: bool = True,
        use_global_lf: bool = False,
        max_offset: float = 4.0,
    ):
        super().__init__()
        self.channels = channels
        self.use_reliability = use_reliability
        self.use_align = use_align
        self.align_hf = align_hf
        self.use_global_lf = use_global_lf
        self.max_offset = float(max_offset)

        self.dwt = HaarDWT2d()
        self.idwt = HaarIDWT2d()

        # Step 2: Spatial reliability gate using both low-frequency contrast and HF energy
        rel_mid = max(channels // 2, 32)
        self.rel_net = nn.Sequential(
            Conv(channels * 3 + 2, rel_mid, 1, 1),
            nn.Conv2d(rel_mid, rel_mid, 3, 1, 1, groups=rel_mid, bias=False),
            nn.BatchNorm2d(rel_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(rel_mid, 2, 1, 1, bias=True),
        )
        # Initialize reliability logits to zero -> balanced 0.5 / 0.5 at epoch 0
        nn.init.zeros_(self.rel_net[-1].weight)
        nn.init.zeros_(self.rel_net[-1].bias)

        # Step 3: Shared low-frequency offset estimator (predicts 2D pixel shift in LL space)
        off_mid = max(channels // 4, 32)
        self.offset_net = nn.Sequential(
            Conv(channels * 2, off_mid, 1, 1),
            nn.Conv2d(off_mid, off_mid, 3, 1, 1, groups=off_mid, bias=False),
            nn.BatchNorm2d(off_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(off_mid, 2, 1, 1, bias=True),
        )
        # Zero-init offset prediction -> exact identity warp at initialization
        nn.init.zeros_(self.offset_net[-1].weight)
        nn.init.zeros_(self.offset_net[-1].bias)

        # Step 4a: Low-frequency fusion (local depthwise + optional O(N) global context at P4/P5)
        self.lf_local = nn.Sequential(
            Conv(channels * 2, channels, 1, 1),
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.lf_global = (
            LightweightLinearCrossAttention(channels, num_heads=4, pool_size=4)
            if use_global_lf else None
        )

        # Step 4b: High-frequency reliability-gated denoising & background clutter suppression
        self.hf_refine = nn.Sequential(
            nn.Conv2d(3 * channels, 3 * channels, 3, 1, 1, groups=3 * channels, bias=False),
            nn.BatchNorm2d(3 * channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(3 * channels, 3 * channels, 1, 1, groups=3, bias=False),
            nn.BatchNorm2d(3 * channels),
        )
        # Lightweight spatial clutter gate on HF (inspired by SET background smoothing)
        self.hf_clutter_gate = nn.Sequential(
            nn.Conv2d(3 * channels, 1, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # Output spatial residual projection
        self.out_proj = Conv(channels, channels, 1, 1)

        # Cached tensors for visualization & M3 reliability-weighted mono-modal distillation
        self.last_reliability: tuple[torch.Tensor, torch.Tensor] | None = None
        self.last_offsets: tuple[torch.Tensor, torch.Tensor] | None = None

    @staticmethod
    def _warp_feature(feat: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Differentiably warp (B, C, H, W) using pixel-unit offset (B, 2, H, W)."""
        b, _, h, w = feat.shape
        device, dtype = feat.device, feat.dtype
        ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=dtype)
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        base_x = grid_x.unsqueeze(0).expand(b, -1, -1)
        base_y = grid_y.unsqueeze(0).expand(b, -1, -1)

        norm_dx = offset[:, 0].to(dtype=dtype) * (2.0 / float(w))
        norm_dy = offset[:, 1].to(dtype=dtype) * (2.0 / float(h))
        grid = torch.stack((base_x + norm_dx, base_y + norm_dy), dim=-1)
        return F.grid_sample(feat, grid, mode='bilinear', padding_mode='border', align_corners=False)

    def forward(
        self,
        rgb: torch.Tensor,
        ir: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Fuse RGB and IR features at one pyramid level.

        Returns:
            fused: (B, C, H, W) fused spatial feature.
            hf_fused: (B, 3C, H', W') aligned & denoised HF wavelet sub-bands for M3 upsampling.
            reliability: (w_rgb, w_ir) each of shape (B, 1, H', W').
        """
        if rgb.shape != ir.shape:
            raise ValueError(f'RG-WAF expects matching RGB/IR shapes, got {rgb.shape} and {ir.shape}')
        target_size = (rgb.shape[-2], rgb.shape[-1])

        # 1. Lossless 2D Haar DWT
        l_rgb, h_rgb = self.dwt(rgb)
        l_ir, h_ir = self.dwt(ir)

        # 2. Local spatial reliability gating BEFORE alignment
        if self.use_reliability:
            hf_energy_rgb = h_rgb.abs().mean(dim=1, keepdim=True)
            hf_energy_ir = h_ir.abs().mean(dim=1, keepdim=True)
            rel_in = torch.cat(
                (l_rgb, l_ir, (l_rgb - l_ir).abs(), hf_energy_rgb, hf_energy_ir),
                dim=1,
            )
            rel_weights = F.softmax(self.rel_net(rel_in), dim=1)
            w_rgb, w_ir = rel_weights[:, 0:1], rel_weights[:, 1:2]
        else:
            w_rgb = l_rgb.new_full((l_rgb.shape[0], 1, l_rgb.shape[2], l_rgb.shape[3]), 0.5)
            w_ir = w_rgb
        self.last_reliability = (w_rgb.detach(), w_ir.detach())

        # 3. Reliability-anchored low-frequency offset estimation -> shared LF & HF alignment
        if self.use_align:
            l_anchor = w_rgb * l_rgb + w_ir * l_ir
            # High-reliability modality stays anchored; lower-reliability modality warps toward anchor
            off_rgb = self.max_offset * torch.tanh(self.offset_net(torch.cat((l_rgb, l_anchor), dim=1))) * (1.0 - w_rgb)
            off_ir = self.max_offset * torch.tanh(self.offset_net(torch.cat((l_ir, l_anchor), dim=1))) * (1.0 - w_ir)
            self.last_offsets = (off_rgb.detach(), off_ir.detach())

            l_rgb_a = self._warp_feature(l_rgb, off_rgb)
            l_ir_a = self._warp_feature(l_ir, off_ir)
            if self.align_hf:
                h_rgb_a = self._warp_feature(h_rgb, off_rgb)
                h_ir_a = self._warp_feature(h_ir, off_ir)
            else:
                h_rgb_a, h_ir_a = h_rgb, h_ir
        else:
            self.last_offsets = None
            l_rgb_a, l_ir_a = l_rgb, l_ir
            h_rgb_a, h_ir_a = h_rgb, h_ir

        # 4a. Low-frequency complementary fusion
        l_weighted = w_rgb * l_rgb_a + w_ir * l_ir_a
        l_fused = l_weighted + self.lf_local(torch.cat((w_rgb * l_rgb_a, w_ir * l_ir_a), dim=1))
        if self.lf_global is not None:
            l_fused = self.lf_global(l_fused, l_rgb_a + l_ir_a)

        # 4b. High-frequency reliability-gated denoising & clutter suppression
        h_weighted = w_rgb * h_rgb_a + w_ir * h_ir_a
        h_refined = h_weighted + self.hf_refine(h_weighted)
        h_fused = h_refined * self.hf_clutter_gate(h_refined)

        # 4c. Inverse Haar DWT reconstruction + reliability-weighted spatial residual
        recon = self.idwt(l_fused, h_fused, target_size=target_size)
        w_rgb_up = F.interpolate(w_rgb, size=target_size, mode='bilinear', align_corners=False)
        w_ir_up = F.interpolate(w_ir, size=target_size, mode='bilinear', align_corners=False)
        spatial_res = w_rgb_up * rgb + w_ir_up * ir
        fused = self.out_proj(recon + spatial_res)
        return fused, h_fused, (w_rgb, w_ir)


# =============================================================================
# M3-A: High-Frequency Wavelet-Guided Detail-Preserving Upsample (Neck)
# =============================================================================

class HFGuidedUpsample(nn.Module):
    """M3-A: Inverse-wavelet high-frequency detail-preserving upsampler for the PANet Neck.

    Replaces `nn.Upsample(scale_factor=2)` in the top-down Neck path. Uses M2's aligned &
    denoised high-frequency wavelet sub-bands (`hf_guide`, shape B x 3*c_hf x H x W) gated
    by deep semantic context (`x_low`, shape B x c_in x H x W), and synthesizes exact 2x
    high-frequency edge residuals via zero-conv `HaarIDWT2d(None, H_gated)`.
    """

    def __init__(self, c_in: int, c_hf: int, init_scale: float = 0.1):
        super().__init__()
        self.c_in = c_in
        self.c_hf = c_hf
        self.idwt = HaarIDWT2d()
        # Semantic gate generated from deep low-res feature x_low
        self.sem_gate = nn.Sequential(
            nn.Conv2d(c_in, c_hf, 1, 1, bias=False),
            nn.BatchNorm2d(c_hf),
            nn.Sigmoid(),
        )
        # Project synthesized 2x high-frequency residual from c_hf to c_in
        self.out_proj = Conv(c_hf, c_in, 1, 1, act=False)
        self.beta = nn.Parameter(torch.full((1, c_in, 1, 1), float(init_scale)))

    def forward(self, inputs: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x_low, hf_guide = inputs
        # Ensure spatial alignment between deep semantic tensor and M2 HF sub-band
        if x_low.shape[-2:] != hf_guide.shape[-2:]:
            hf_guide = F.interpolate(hf_guide, size=x_low.shape[-2:], mode='bilinear', align_corners=False)

        base_up = F.interpolate(x_low, scale_factor=2, mode='bilinear', align_corners=False)
        target_size = (base_up.shape[-2], base_up.shape[-1])

        # Gate all 3 directional HF bands (LH, HL, HH) with deep semantic mask
        gate = self.sem_gate(x_low)  # (B, c_hf, H, W)
        b, _, h, w = gate.shape
        hf_split = hf_guide.view(b, self.c_hf, 3, h, w)
        hf_gated = (hf_split * gate.unsqueeze(2)).reshape(b, 3 * self.c_hf, h, w)

        # Synthesize pure high-frequency 2x detail via zero-conv inverse Haar transform
        hf_detail_2x = self.idwt(None, hf_gated, target_size=target_size)
        return base_up + self.beta * self.out_proj(hf_detail_2x)


# =============================================================================
# M3-B: Training-Only Reliability-Weighted Online Mono-Modal Self-Distillation
# =============================================================================

class ReliabilityWeightedMonoAuxDistill(nn.Module):
    """M3-B: Training-only reliability-weighted mono-modal feature self-distillation.

    Prevents single-modality representation degradation ("modality laziness") during joint
    RGB-IR training without requiring pre-trained offline mono-modal teacher checkpoints.
    Completely bypassed during eval/inference (0 extra latency/FLOPs) and safely removable
    via `strip_aux_modules()`.
    """

    def __init__(self, channels_list: tuple[int, ...], weight: float = 0.15):
        super().__init__()
        self.weight = float(weight)
        self.rgb_proj = nn.ModuleList([nn.Conv2d(c, c, 1, 1, bias=False) for c in channels_list])
        self.ir_proj = nn.ModuleList([nn.Conv2d(c, c, 1, 1, bias=False) for c in channels_list])

    def forward(
        self,
        rgb_feats: list[torch.Tensor],
        ir_feats: list[torch.Tensor],
        fused_feats: list[torch.Tensor],
        reliabilities: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        total = rgb_feats[0].new_zeros(())
        eps = 1e-6
        for proj_r, proj_i, fr, fi, ff, (wr, wi) in zip(
            self.rgb_proj, self.ir_proj, rgb_feats, ir_feats, fused_feats, reliabilities
        ):
            target = ff.detach()
            h, w = target.shape[-2:]
            wr_up = F.interpolate(wr.detach(), size=(h, w), mode='bilinear', align_corners=False)
            wi_up = F.interpolate(wi.detach(), size=(h, w), mode='bilinear', align_corners=False)

            cos_r = 1.0 - F.cosine_similarity(proj_r(fr), target, dim=1, eps=eps).unsqueeze(1)
            cos_i = 1.0 - F.cosine_similarity(proj_i(fi), target, dim=1, eps=eps).unsqueeze(1)

            # Weight distillation strictly by local modality reliability so degraded regions are not forced
            loss_r = (wr_up * cos_r).sum() / (wr_up.sum() + eps)
            loss_i = (wi_up * cos_i).sum() / (wi_up.sum() + eps)
            total = total + 0.5 * (loss_r + loss_i)
        return (total / max(len(fused_feats), 1)) * self.weight


# =============================================================================
# Unified Backbone Wrapper: RGBIRDualBackboneRWFD (Full + Clean Ablation Toggles)
# =============================================================================

class RGBIRDualBackboneRWFD(RGBIRDualBackbone):
    """Dual-Stream YOLOv8 RGB-IR backbone integrating M1 + M2 + M3-B with ablation switches.

    Outputs 5 tensors for declarative YAML Neck routing via `FeatureSelect`:
      [0]: Fused P3 (B, c2, H/8,  W/8)
      [1]: Fused P4 (B, c3, H/16, W/16)
      [2]: Fused P5 (B, c4, H/32, W/32)
      [3]: Aligned & denoised HF_P3 (B, 3*c2, H/16, W/16) -> feeds M3 HFGuidedUpsample (P4->P3)
      [4]: Aligned & denoised HF_P4 (B, 3*c3, H/32, W/32) -> feeds M3 HFGuidedUpsample (P5->P4)
    """

    def __init__(
        self,
        c1: int,
        channels: tuple[int, ...] = (32, 64, 128, 256, 512),
        repeats: tuple[int, ...] = (1, 2, 2, 1),
        c_ir: int = 1,
        use_m1: bool = True,
        use_m2: bool = True,
        use_reliability: bool = True,
        use_align: bool = True,
        align_hf: bool = True,
        use_global_lf: bool = True,
        max_offset: float = 4.0,
        aux_distill_weight: float = 0.15,
    ):
        super().__init__(c1, channels, repeats, c_ir)
        c0, c1_mid, c2, c3, c4 = channels
        self.use_m1 = bool(use_m1)
        self.use_m2 = bool(use_m2)
        self.aux_distill_weight = float(aux_distill_weight)

        # M1: Pretrained-friendly modality-asymmetric shallow adapters (after stem & P3)
        if self.use_m1:
            self.rgb_adapter_stem = RGBFrequencyEdgeAdapter(c1_mid)
            self.rgb_adapter_p3 = RGBFrequencyEdgeAdapter(c2)
            self.ir_adapter_stem = IRGaussianPinwheelAdapter(c1_mid)
            self.ir_adapter_p3 = IRGaussianPinwheelAdapter(c2)
        else:
            self.rgb_adapter_stem = nn.Identity()
            self.rgb_adapter_p3 = nn.Identity()
            self.ir_adapter_stem = nn.Identity()
            self.ir_adapter_p3 = nn.Identity()

        # M2: Reliability-Guided Wavelet Alignment & Fusion at P3/P4/P5
        output_channels = (c2, c3, c4)
        if self.use_m2:
            global_flags = (False, bool(use_global_lf), bool(use_global_lf))
            self.fusions = nn.ModuleList([
                ReliabilityGuidedWaveletFusion(
                    ch,
                    use_reliability=use_reliability,
                    use_align=use_align,
                    align_hf=align_hf,
                    use_global_lf=g_flag,
                    max_offset=max_offset,
                )
                for ch, g_flag in zip(output_channels, global_flags)
            ])
            self.fallback_dwt = None
        else:
            self.fusions = nn.ModuleList([Conv(ch * 2, ch, 1, 1) for ch in output_channels])
            self.fallback_dwt = HaarDWT2d()

        # M3-B: Training-only reliability-weighted online mono-modal self-distillation
        if self.aux_distill_weight > 0:
            self.aux_distill: ReliabilityWeightedMonoAuxDistill | None = ReliabilityWeightedMonoAuxDistill(
                output_channels, weight=self.aux_distill_weight
            )
        else:
            self.aux_distill = None

        self._cached_aux_loss: torch.Tensor | None = None
        # Expose exact channel list for parse_model -> FeatureSelect [0..4]
        self.out_channels = [c2, c3, c4, c2, c3]

    def _forward_rgb(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.rgb_adapter_stem(self.rgb_stem(x))
        p3 = self.rgb_adapter_p3(self.rgb_p3(x))
        p4 = self.rgb_p4(p3)
        p5 = self.rgb_p5(p4)
        return [p3, p4, p5]

    def _forward_ir(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.ir_adapter_stem(self.ir_stem(x))
        p3 = self.ir_adapter_p3(self.ir_p3(x))
        p4 = self.ir_p4(p3)
        p5 = self.ir_p5(p4)
        return [p3, p4, p5]

    def pop_aux_loss(self) -> torch.Tensor | None:
        """Return and clear the latest training-only mono-modal auxiliary distillation loss."""
        loss = self._cached_aux_loss
        self._cached_aux_loss = None
        return loss

    def strip_aux_modules(self) -> 'RGBIRDualBackboneRWFD':
        """Remove training-only auxiliary distillation layers for zero-overhead deployment."""
        self.aux_distill = None
        self._cached_aux_loss = None
        return self

    def forward(self, x):
        rgb, ir = self._split_input(x)
        if ir is None:
            raise ValueError('RGBIRDualBackboneRWFD requires paired RGB and infrared inputs')

        rgb_feats = self._forward_rgb(rgb)
        ir_feats = self._forward_ir(ir)

        fused: list[torch.Tensor] = []
        hf_list: list[torch.Tensor] = []
        reliabilities: list[tuple[torch.Tensor, torch.Tensor]] = []

        if self.use_m2:
            for fusion, fr, fi in zip(self.fusions, rgb_feats, ir_feats):
                f_out, hf_out, rel = fusion(fr, fi)
                fused.append(f_out)
                hf_list.append(hf_out)
                reliabilities.append(rel)
        else:
            for fuse_conv, fr, fi in zip(self.fusions, rgb_feats, ir_feats):
                f_out = fuse_conv(torch.cat((fr, fi), dim=1))
                _, hf_out = self.fallback_dwt(f_out)
                # Parameter-free local feature-energy reliability fallback (avoids static 0.5/0.5 in dark scenes)
                e_r = F.avg_pool2d(fr.detach().abs().mean(dim=1, keepdim=True), kernel_size=2, stride=2, ceil_mode=True)
                e_i = F.avg_pool2d(fi.detach().abs().mean(dim=1, keepdim=True), kernel_size=2, stride=2, ceil_mode=True)
                if e_r.shape[-2:] != hf_out.shape[-2:]:
                    e_r = F.interpolate(e_r, size=hf_out.shape[-2:], mode='bilinear', align_corners=False)
                    e_i = F.interpolate(e_i, size=hf_out.shape[-2:], mode='bilinear', align_corners=False)
                e_r_norm = e_r / (e_r.mean(dim=(-2, -1), keepdim=True) + 1e-5)
                e_i_norm = e_i / (e_i.mean(dim=(-2, -1), keepdim=True) + 1e-5)
                rel_w = F.softmax(torch.cat((e_r_norm, e_i_norm), dim=1), dim=1)
                fused.append(f_out)
                hf_list.append(hf_out)
                reliabilities.append((rel_w[:, 0:1], rel_w[:, 1:2]))

        # Compute training-only reliability-weighted mono-modal self-distillation (skipped in eval)
        if self.training and self.aux_distill is not None:
            self._cached_aux_loss = self.aux_distill(rgb_feats, ir_feats, fused, reliabilities)
        else:
            self._cached_aux_loss = None

        self.last_fused_shapes = [tuple(feature.shape) for feature in fused]
        # Return [P3, P4, P5, HF_P3, HF_P4]
        return [fused[0], fused[1], fused[2], hf_list[0], hf_list[1]]
