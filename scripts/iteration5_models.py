"""Paired AFFM, residual ASFF-P3 and three-level BiFPN adaptations.

All models are constructed from the pinned YOLO26s YAML. No trained state is
loaded. Controls share all matching initial tensors with their treatment.
"""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel

from iteration4_models import ResidualBranch


class AFFM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.channel = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
                                     nn.ReLU(), nn.Conv2d(hidden, channels, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        weight = (self.channel(F.adaptive_avg_pool2d(x, 1)) +
                  self.channel(F.adaptive_max_pool2d(x, 1))).sigmoid()
        x = x * weight
        spatial = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)
        return x * self.spatial(spatial).sigmoid()


class AttentiveLocalBranch(ResidualBranch):
    def __init__(self, channels, attentive):
        super().__init__(channels, 'E409', channels)
        self.attention = AFFM(channels) if attentive else nn.Identity()

    def forward(self, x):
        source = F.normalize(x, p=2, dim=1, eps=1e-6)
        z = self.activation(self.norm(self.fuse(torch.cat((x, self.project(source)), 1))))
        return x + self.alpha * self.attention(z)


def project(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False),
                         nn.GroupNorm(1, cout), nn.SiLU())


class ASFFP3(nn.Module):
    """Detect-input-only P3 residual; original P4/P5 are not recomputed."""
    def __init__(self, channels, dynamic):
        super().__init__()
        c = channels[0]
        self.dynamic = dynamic
        self.projections = nn.ModuleList(project(cin, c) for cin in channels)
        self.output = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
                                    nn.Conv2d(c, c, 1, bias=False),
                                    nn.GroupNorm(1, c), nn.SiLU())
        self.alpha = nn.Parameter(torch.zeros(()))
        # Create the scorer after the common operations to preserve paired RNG.
        self.scorer = nn.Conv2d(c * 3, 3, 1) if dynamic else None
        if self.scorer is not None:
            nn.init.zeros_(self.scorer.weight)
            nn.init.zeros_(self.scorer.bias)

    def fuse(self, features):
        shape = features[0].shape[-2:]
        aligned = [F.interpolate(p(x), size=shape, mode='nearest')
                   for p, x in zip(self.projections, features, strict=True)]
        if self.scorer is None:
            weights = aligned[0].new_full((features[0].shape[0], 3, *shape), 1 / 3)
        else:
            weights = self.scorer(torch.cat(aligned, 1)).softmax(1)
        fused = sum(weights[:, i:i+1] * x for i, x in enumerate(aligned))
        return self.output(fused), weights

    def forward(self, features):
        fused, _ = self.fuse(features)
        return [features[0] + self.alpha * fused, features[1], features[2]]


class WeightedFusion(nn.Module):
    def __init__(self, count, channels, learned):
        super().__init__()
        if learned:
            self.weights = nn.Parameter(torch.ones(count))
        else:
            self.register_buffer('weights', torch.ones(count))
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.SiLU())

    def forward(self, features):
        weights = self.weights.relu()
        weights = weights / (weights.sum() + 1e-4)
        return self.refine(sum(w * x for w, x in zip(weights, features, strict=True)))


class BiFPN3(nn.Module):
    """One bidirectional cell, P3/P4/P5 only; original Detect channels retained."""
    def __init__(self, inputs, outputs, learned, width=128):
        super().__init__()
        self.projections = nn.ModuleList(project(c, width) for c in inputs)
        self.top4 = WeightedFusion(2, width, learned)
        self.out3 = WeightedFusion(2, width, learned)
        self.out4 = WeightedFusion(3, width, learned)
        self.out5 = WeightedFusion(2, width, learned)
        self.outputs = nn.ModuleList(project(width, c) for c in outputs)

    def forward(self, features):
        p3, p4, p5 = [p(x) for p, x in zip(self.projections, features, strict=True)]
        t4 = self.top4([p4, F.interpolate(p5, size=p4.shape[-2:], mode='nearest')])
        o3 = self.out3([p3, F.interpolate(t4, size=p3.shape[-2:], mode='nearest')])
        o4 = self.out4([p4, t4, F.max_pool2d(o3, 3, 2, 1)])
        o5 = self.out5([p5, F.max_pool2d(o4, 3, 2, 1)])
        return [p(x) for p, x in zip(self.outputs, [o3, o4, o5], strict=True)]


class FusionModel(DetectionModel):
    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        if profile or visualize or embed:
            raise ValueError('Fusion experiment forward does not support profiling/embedding flags')
        saved = []
        for m in self.model:
            if m.i == 11 and hasattr(self, 'i5_bifpn'):
                features = self.i5_bifpn([saved[4], saved[6], saved[10]])
                return self.model[23](features)
            if m.f != -1:
                x = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
            if m.i == 23 and hasattr(self, 'i5_asff'):
                x = self.i5_asff(x)
            x = m(x)
            if m.i == 16 and hasattr(self, 'i5_local'):
                x = self.i5_local(x)
            saved.append(x if m.i in self.save else None)
        return x


def build_model(cfg, nc, channels, variant, verbose=False):
    model = DetectionModel(cfg, nc=nc, ch=channels, verbose=verbose)
    model.__class__ = FusionModel
    model.i5_variant = variant
    outputs = [model.model[i].cv2.conv.out_channels for i in (16, 19, 22)]
    inputs = [model.model[i].cv2.conv.out_channels for i in (4, 6, 10)]
    assert outputs == [128, 256, 512] and inputs == [256, 256, 512]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1042)
        if variant.startswith('E413'):
            model.i5_local = AttentiveLocalBranch(outputs[0], variant.endswith('B'))
        elif variant.startswith('E414'):
            model.i5_asff = ASFFP3(outputs, variant.endswith('B'))
        elif variant.startswith('E415'):
            model.i5_bifpn = BiFPN3(inputs, outputs, variant.endswith('B'))
            # Remove the unused neck parameters, preserving the pinned Detect index.
            for i in range(11, 23):
                module = nn.Identity()
                module.i, module.f, module.type, module.np = i, -1, 'Identity', 0
                model.model[i] = module
        else:
            raise ValueError(f'Unknown fusion condition {variant}')
    return model
