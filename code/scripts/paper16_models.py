"""Stride-4 YOLO26l. Preserve native P3–P5 prediction towers and anchor geometry."""

import torch
from final8_models import DiagnosticLoss as BaseLoss
from final8_models import FinalFusion, LoggedFusion
from paper16_data import config
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.tal import TaskAlignedAssigner
from ultralytics.utils.torch_utils import initialize_weights


class CountAssigner(TaskAlignedAssigner):
    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        mask = result[3]
        counts = (64, 16, 4, 1) if self.paper16_p2 else (16, 4, 1)
        cells = mask.shape[1] // sum(counts)
        self.last_counts = torch.stack([x.sum() for x in mask.split([cells * s for s in counts], 1)])
        return result


class DiagnosticLoss(BaseLoss):
    def __init__(self, model):
        super().__init__(model)
        for branch in (self.one2many, self.one2one):
            # In pinned 8.4.0 only the search window reads assigner.stride.
            # Loss/decoder stride remains [4,8,16,32].
            branch.assigner.stride = [8, 16, 32]
            branch.assigner.__class__ = CountAssigner
            branch.assigner.paper16_p2 = hasattr(model, "p2")


class DetailPath(nn.Module):
    def __init__(self, use_c2):
        super().__init__()
        self.use_c2 = use_c2
        self.detail = nn.Conv2d(256, 64, 1, bias=False)
        self.semantic = nn.Conv2d(256, 64, 1, bias=False)
        self.output = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
            nn.Conv2d(128, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
        )

    def forward(self, c2, p3):
        detail = self.detail(c2)
        semantic = F.interpolate(self.semantic(p3), size=c2.shape[-2:], mode="nearest")
        return self.output(torch.cat([detail, semantic], 1))


class TrackingHeadMixin:
    def get_topk_index(self, scores, max_det):
        values, labels, indices = super().get_topk_index(scores, max_det)
        if getattr(self, "track_topk", False):
            self.p2_selected += int((indices < scores.shape[1] // 85 * 64).sum())
            self.total_selected += indices.numel()
        return values, labels, indices


class TrackingHead(TrackingHeadMixin, Detect):
    pass


class P2Model(LoggedFusion):
    def i9_diagnostics(self):
        return super().i9_diagnostics() if hasattr(self, "i5_asff") else {}

    def init_criterion(self):
        return DiagnosticLoss(self)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        saved = []
        for m in self.model:
            if m.f != -1:
                x = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
            if m.i == 23:
                # Retain the stride-4 feature map from C2 alongside P3–P5.
                pyramid = self.i5_asff(x)
                return m([self.p2(saved[2], pyramid[0]), *pyramid])
            x = m(x)
            saved.append(x if m.i in self.save or m.i == 2 else None)
        raise RuntimeError("Unexpected YOLO26l graph")


def build_model(cfg, nc, channels, identifier, verbose=False):
    settings = config()
    model = DetectionModel(cfg, nc=nc, ch=channels, verbose=verbose)
    model.__class__ = P2Model
    model.input_mean, model.input_std = 0.0, 1.0
    head = model.model[-1]
    assert type(head) is Detect and head.i == 23 and head.end2end and head.nc == 14
    assert [model.model[i].cv2.conv.out_channels for i in (2, 16, 19, 22)] == [256, 256, 512, 512]
    model.paper16_init = {"kind": "random", "transferred_tensors": 0}
    if identifier != "E1200":
        raise ValueError("Only the E1200 architecture is supported")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1042)
        model.i5_asff = FinalFusion([256, 512, 512], settings["modules"][identifier])
        torch.random.default_generator.manual_seed(1142)
        model.p2 = DetailPath(True)
        level = Detect(nc=nc, reg_max=head.reg_max, end2end=True, ch=(64,))
        level.stride = torch.tensor([4.0])
        level.bias_init()
        initialize_weights(level)
        initialize_weights(model.p2)
        for key in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
            getattr(head, key).insert(0, getattr(level, key)[0])
        head.nl = 4
        head.__class__ = TrackingHead
        model.stride = head.stride = torch.tensor([4.0, 8.0, 16.0, 32.0])
    return model
