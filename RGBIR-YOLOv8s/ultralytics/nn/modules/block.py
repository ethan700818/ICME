# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Block modules
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv
from .transformer import TransformerBlock

__all__ = ('CrossModalSpatialSemanticComplementaryMapping', 'DFL', 'DirectionalMultiKernelPerception',
           'FeatureSelect', 'HGBlock', 'HGStem', 'RGBIRDualBackbone', 'RGBIRDualBackboneCMSSCMDMKP',
           'SPP', 'SPPF', 'C1', 'C2', 'C3', 'C2f', 'C3x', 'C3TR', 'C3Ghost',
           'GhostBottleneck', 'Bottleneck', 'BottleneckCSP', 'Proto', 'RepC3')


class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).
    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        b, c, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLOv8 mask Proto module for segmentation models."""

    def __init__(self, c1, c_=256, c2=32):  # ch_in, number of protos, number of masks
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """Performs a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.
    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2):
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """HG_Block of PPHGNetV2 with 2 convolutions and LightConv.
    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2, k=3, n=6, lightconv=False, shortcut=False, act=nn.ReLU()):
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):  # equivalent to SPP(k=(5, 9, 13))
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1, c2, n=1):  # ch_in, ch_out, number
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x):
        """Applies cross-convolutions to input in the C3 module."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)

        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class FeatureSelect(nn.Module):
    """Select one tensor from a feature list produced by a backbone wrapper."""

    def __init__(self, index=0):
        super().__init__()
        self.index = index

    def forward(self, x):
        return x[self.index]


class CrossModalSpatialSemanticComplementaryMapping(nn.Module):
    """Reciprocally map spatial and semantic information between paired RGB and infrared features."""

    def __init__(self, channels, semantic_ratio=0.75):
        super().__init__()
        if channels < 4:
            raise ValueError(f'CM-SSCM requires at least 4 channels, got {channels}')
        if not 0 < semantic_ratio < 1:
            raise ValueError(f'semantic_ratio must be between 0 and 1, got {semantic_ratio}')

        semantic_channels = int(round(channels * semantic_ratio))
        semantic_channels = min(max(semantic_channels, 1), channels - 1)
        spatial_channels = channels - semantic_channels
        self.channels = channels
        self.semantic_channels = semantic_channels
        self.spatial_channels = spatial_channels

        self.rgb_semantic = self._make_semantic_transform(semantic_channels, channels)
        self.ir_semantic = self._make_semantic_transform(semantic_channels, channels)
        self.rgb_spatial = Conv(spatial_channels, channels, 1, 1)
        self.ir_spatial = Conv(spatial_channels, channels, 1, 1)
        self.rgb_channel_guidance = self._make_channel_guidance(channels)
        self.ir_channel_guidance = self._make_channel_guidance(channels)
        self.rgb_spatial_guidance = self._make_spatial_guidance(channels)
        self.ir_spatial_guidance = self._make_spatial_guidance(channels)
        self.fuse = Conv(channels * 2, channels, 1, 1)
        self.residual = Conv(channels, channels, 1, 1, act=False)

    @staticmethod
    def _make_semantic_transform(input_channels, output_channels):
        return nn.Sequential(
            Conv(input_channels, input_channels, 3, 1),
            Conv(input_channels, input_channels, 3, 1),
            Conv(input_channels, output_channels, 1, 1),
        )

    @staticmethod
    def _make_channel_guidance(channels):
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _make_spatial_guidance(channels):
        return nn.Sequential(
            nn.Conv2d(channels, 1, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def _transform(self, feature, semantic_transform, spatial_transform):
        semantic, spatial = torch.split(feature, [self.semantic_channels, self.spatial_channels], dim=1)
        return semantic_transform(semantic), spatial_transform(spatial)

    def forward(self, rgb, ir=None):
        """Fuse equal-shaped RGB and infrared features, or preserve RGB when infrared is unavailable."""
        if ir is None:
            return rgb
        if rgb.shape != ir.shape:
            raise ValueError(f'RGB and infrared features must have the same shape, got {rgb.shape} and {ir.shape}')
        if rgb.ndim != 4 or rgb.shape[1] != self.channels:
            raise ValueError(f'CM-SSCM expects BCHW features with {self.channels} channels, got {rgb.shape}')

        rgb_semantic, rgb_spatial = self._transform(rgb, self.rgb_semantic, self.rgb_spatial)
        ir_semantic, ir_spatial = self._transform(ir, self.ir_semantic, self.ir_spatial)
        rgb_enhanced = (
            rgb_semantic * self.ir_spatial_guidance(ir_spatial)
            + rgb_spatial * self.ir_channel_guidance(ir_semantic)
        )
        ir_enhanced = (
            ir_semantic * self.rgb_spatial_guidance(rgb_spatial)
            + ir_spatial * self.rgb_channel_guidance(rgb_semantic)
        )
        fused = self.fuse(torch.cat((rgb_enhanced, ir_enhanced), dim=1))
        return fused + self.residual((rgb + ir) * 0.5)


class DirectionalMultiKernelPerception(nn.Module):
    """Aggregate sequential multi-kernel and factorized directional depthwise responses."""

    def __init__(self, channels):
        super().__init__()
        if channels < 1:
            raise ValueError(f'DMKP requires a positive channel count, got {channels}')
        self.channels = channels
        self.dw3 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.pw3 = Conv(channels, channels, 1, 1)
        self.dw5 = nn.Conv2d(channels, channels, 5, 1, 2, groups=channels, bias=False)
        self.pw5 = Conv(channels, channels, 1, 1)
        self.dw7 = nn.Conv2d(channels, channels, 7, 1, 3, groups=channels, bias=False)
        self.horizontal5 = nn.Conv2d(channels, channels, (1, 5), 1, (0, 2), groups=channels, bias=False)
        self.vertical5 = nn.Conv2d(channels, channels, (5, 1), 1, (2, 0), groups=channels, bias=False)
        self.horizontal7 = nn.Conv2d(channels, channels, (1, 7), 1, (0, 3), groups=channels, bias=False)
        self.vertical7 = nn.Conv2d(channels, channels, (7, 1), 1, (3, 0), groups=channels, bias=False)
        self.weight_generator = nn.Conv2d(channels * 5, 5, 1, 1)
        self.project = Conv(channels, channels, 1, 1, act=False)

    def forward(self, x):
        """Refine one BCHW feature map while preserving its shape."""
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f'DMKP expects BCHW features with {self.channels} channels, got {x.shape}')

        response3 = self.dw3(x)
        response5 = self.dw5(self.pw3(response3))
        response7 = self.dw7(self.pw5(response5))
        horizontal = (self.horizontal5(x) + self.horizontal7(x)) * 0.5
        vertical = (self.vertical5(x) + self.vertical7(x)) * 0.5
        responses = (response3, response5, response7, horizontal, vertical)
        descriptor = torch.cat([F.adaptive_avg_pool2d(response, 1) for response in responses], dim=1)
        weights = self.weight_generator(descriptor).softmax(dim=1)
        combined = sum(response * weights[:, index:index + 1] for index, response in enumerate(responses))
        return x + self.project(combined)


class RGBIRDualBackbone(nn.Module):
    """YOLOv8-style dual RGB/IR backbone with P3/P4/P5 add fusion before the neck."""

    def __init__(self, c1, channels=(16, 32, 64, 128, 256), repeats=(1, 2, 2, 1), c_ir=1):
        super().__init__()
        c0, c1_mid, c2, c3, c4 = channels
        r0, r1, r2, r3 = repeats
        self.rgb_stem = nn.Sequential(
            Conv(c1, c0, 3, 2),
            Conv(c0, c1_mid, 3, 2),
            C2f(c1_mid, c1_mid, r0, True),
        )
        self.rgb_p3 = nn.Sequential(Conv(c1_mid, c2, 3, 2), C2f(c2, c2, r1, True))
        self.rgb_p4 = nn.Sequential(Conv(c2, c3, 3, 2), C2f(c3, c3, r2, True))
        self.rgb_p5 = nn.Sequential(Conv(c3, c4, 3, 2), C2f(c4, c4, r3, True), SPPF(c4, c4, 5))

        self.ir_stem = nn.Sequential(
            Conv(c_ir, c0, 3, 2),
            Conv(c0, c1_mid, 3, 2),
            C2f(c1_mid, c1_mid, r0, True),
        )
        self.ir_p3 = nn.Sequential(Conv(c1_mid, c2, 3, 2), C2f(c2, c2, r1, True))
        self.ir_p4 = nn.Sequential(Conv(c2, c3, 3, 2), C2f(c3, c3, r2, True))
        self.ir_p5 = nn.Sequential(Conv(c3, c4, 3, 2), C2f(c4, c4, r3, True), SPPF(c4, c4, 5))

        self.out_channels = [c2, c3, c4]
        self.last_fused_shapes = None

    @staticmethod
    def _split_input(x):
        if isinstance(x, dict):
            return x['img'], x.get('img_ir')
        if isinstance(x, (tuple, list)) and len(x) == 2:
            return x
        return x, None

    def _forward_branch(self, x, stem, p3, p4, p5):
        x = stem(x)
        p3_out = p3(x)
        p4_out = p4(p3_out)
        p5_out = p5(p4_out)
        return [p3_out, p4_out, p5_out]

    def forward(self, x):
        rgb, ir = self._split_input(x)
        rgb_feats = self._forward_branch(rgb, self.rgb_stem, self.rgb_p3, self.rgb_p4, self.rgb_p5)
        ir_feats = None if ir is None else self._forward_branch(ir, self.ir_stem, self.ir_p3, self.ir_p4, self.ir_p5)
        if ir_feats is None:
            raise ValueError('RGBIRDualBackbone requires paired RGB and infrared inputs')
        return rgb_feats, ir_feats


class RGBIRDualBackboneBaseline(RGBIRDualBackbone):
    """Clean Dual-Stream YOLOv8 RGB-IR baseline with simple Concat+1x1 Conv or Add fusion at P3-P5."""

    def __init__(self, c1, channels=(32, 64, 128, 256, 512), repeats=(1, 2, 2, 1), c_ir=1, fusion_mode='concat'):
        super().__init__(c1, channels, repeats, c_ir)
        if fusion_mode not in {'concat', 'add'}:
            raise ValueError(f"fusion_mode must be 'concat' or 'add', got {fusion_mode!r}")
        self.fusion_mode = fusion_mode
        output_channels = (channels[2], channels[3], channels[4])
        if fusion_mode == 'concat':
            self.fuse_layers = nn.ModuleList([Conv(ch * 2, ch, 1, 1) for ch in output_channels])
        else:
            self.fuse_layers = None

    def forward(self, x):
        """Return fused P3/P4/P5 features from paired RGB and infrared inputs."""
        rgb, ir = self._split_input(x)
        if ir is None:
            raise ValueError('RGBIRDualBackboneBaseline requires paired RGB and infrared inputs')
        rgb_feats = self._forward_branch(rgb, self.rgb_stem, self.rgb_p3, self.rgb_p4, self.rgb_p5)
        ir_feats = self._forward_branch(ir, self.ir_stem, self.ir_p3, self.ir_p4, self.ir_p5)
        if self.fusion_mode == 'concat':
            fused = [
                fuse(torch.cat((rgb_feat, ir_feat), dim=1))
                for fuse, rgb_feat, ir_feat in zip(self.fuse_layers, rgb_feats, ir_feats)
            ]
        else:
            fused = [rgb_feat + ir_feat for rgb_feat, ir_feat in zip(rgb_feats, ir_feats)]
        self.last_fused_shapes = [tuple(feature.shape) for feature in fused]
        return fused


class RGBIRDualBackboneCMSSCMDMKP(RGBIRDualBackbone):
    """Dual RGB-IR backbone with CM-SSCM fusion at P3-P5 and DMKP refinement at P5."""

    def __init__(self, c1, channels=(16, 32, 64, 128, 256), repeats=(1, 2, 2, 1), c_ir=1,
                 semantic_ratios=(0.75, 0.75, 0.25)):
        if len(semantic_ratios) != 3:
            raise ValueError('CM-SSCM requires three semantic ratios for P3, P4, and P5')
        super().__init__(c1, channels, repeats, c_ir)
        output_channels = (channels[2], channels[3], channels[4])
        self.semantic_ratios = tuple(semantic_ratios)
        self.cm_sscm = nn.ModuleList([
            CrossModalSpatialSemanticComplementaryMapping(channel, ratio)
            for channel, ratio in zip(output_channels, self.semantic_ratios)
        ])
        self.dmkp = DirectionalMultiKernelPerception(output_channels[-1])

    def forward(self, x):
        """Return CM-SSCM fused P3/P4/P5 features with DMKP applied to P5."""
        rgb, ir = self._split_input(x)
        if ir is None:
            raise ValueError('CM-SSCM + DMKP requires paired RGB and infrared inputs')
        rgb_feats = self._forward_branch(rgb, self.rgb_stem, self.rgb_p3, self.rgb_p4, self.rgb_p5)
        ir_feats = self._forward_branch(ir, self.ir_stem, self.ir_p3, self.ir_p4, self.ir_p5)
        fused = [
            mapping(rgb_feat, ir_feat)
            for mapping, rgb_feat, ir_feat in zip(self.cm_sscm, rgb_feats, ir_feats)
        ]
        fused[-1] = self.dmkp(fused[-1])
        self.last_fused_shapes = [tuple(feature.shape) for feature in fused]
        return fused


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR instance and set default parameters."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1, c2, n=3, e=1.0):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x):
        """Forward pass of RT-DETR neck layer."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with GhostBottleneck()."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize 'SPP' module with various pooling sizes for spatial pyramid pooling."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=3, s=1):  # ch_in, ch_out, kernel, stride
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False))  # pw-linear
        self.shortcut = nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1,
                                                                            act=False)) if s == 2 else nn.Identity()

    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):  # ch_in, ch_out, shortcut, groups, kernels, expand
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        # self.cv1 = SCConv(c_)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        # self.cv2 = SCConv(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLOv5 FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):  # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Applies a CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))
