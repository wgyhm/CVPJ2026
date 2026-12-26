"""ASFF at the input of the P3 detection tower."""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss


def project(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.GroupNorm(1, cout), nn.SiLU())


class DiagnosticLoss(E2ELoss):
    def __call__(self, preds, batch):
        preds = self.one2many.parse_output(preds)
        many = self.one2many.loss(preds["one2many"], batch)
        one = self.one2one.loss(preds["one2one"], batch)
        objective = many[0] * self.o2m + one[0] * self.o2o
        n = len(batch["img"])
        self.last_diagnostic = {
            "images": n,
            "objective": float(objective.detach().sum() / n),
            "one2many": float(many[0].detach().sum() / n),
            "one2one": float(one[0].detach().sum() / n),
        }
        return objective, one[1]


class FinalFusion(nn.Module):
    def __init__(self, channels, kind):
        super().__init__()
        assert channels == [256, 512, 512] and kind == "asff"
        self.kind = kind
        c = channels[0]
        self.projections = nn.ModuleList(project(cin, c) for cin in channels)
        self.output = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.Conv2d(c, c, 1, bias=False),
            nn.GroupNorm(1, c),
            nn.SiLU(),
        )
        self.alpha = nn.Parameter(torch.zeros(()))
        self.scorer = nn.Conv2d(c * 3, 3, 1)
        nn.init.zeros_(self.scorer.weight)
        nn.init.zeros_(self.scorer.bias)

    def forward(self, features):
        p3, p4, p5 = features
        aligned = [
            F.interpolate(proj(x), size=p3.shape[-2:], mode="nearest")
            for proj, x in zip(self.projections, features, strict=True)
        ]
        weights = self.scorer(torch.cat(aligned, 1)).softmax(1)
        fused = self.output(sum(weights[:, i : i + 1] * x for i, x in enumerate(aligned)))
        result = p3 + self.alpha * fused
        with torch.no_grad():
            a = weights.detach()
            self.last_weights = {
                "scale_mean": a.mean((0, 2, 3)).cpu().tolist(),
                "scale_std": a.std((0, 2, 3)).cpu().tolist(),
                "mean_entropy": float(-(a * a.clamp_min(1e-12).log()).sum(1).mean()),
                "residual_rms_ratio": float(
                    (self.alpha * fused).square().mean().sqrt()
                    / p3.square().mean().sqrt().clamp_min(1e-12)
                ),
            }
        return [result, p4, p5]


class LoggedFusion(DetectionModel):
    def init_criterion(self):
        return DiagnosticLoss(self)

    def i9_diagnostics(self):
        b = self.i5_asff
        out = {"residual_alpha": float(b.alpha.detach()), **getattr(b, "last_weights", {})}
        out["scorer_norm"] = float(b.scorer.weight.detach().norm())
        return out
