"""YOLO26l Detect-input-only ASFF/GAP ablations; all initialization is fresh."""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss
from iteration5_models import FusionModel, project
from iteration6_models import NormalizedDetectionModel


class DiagnosticLoss(E2ELoss):
    def __call__(self, preds, batch):
        preds = self.one2many.parse_output(preds)
        many = self.one2many.loss(preds['one2many'], batch)
        one = self.one2one.loss(preds['one2one'], batch)
        objective = many[0] * self.o2m + one[0] * self.o2o
        n = len(batch['img'])
        self.last_diagnostic = {'images': n, 'objective': float(objective.detach().sum()/n),
            'one2many': float(many[0].detach().sum()/n), 'one2one': float(one[0].detach().sum()/n)}
        return objective, one[1]


class FinalFusion(nn.Module):
    def __init__(self, channels, kind):
        super().__init__()
        assert channels == [256, 512, 512] and kind in ('asff_gap', 'asff', 'uniform_gap')
        self.kind = kind
        c = channels[0]
        self.projections = nn.ModuleList(project(cin, c) for cin in channels)
        self.output = nn.Sequential(nn.Conv2d(c,c,3,padding=1,groups=c,bias=False),
            nn.Conv2d(c,c,1,bias=False), nn.GroupNorm(1,c), nn.SiLU())
        self.alpha = nn.Parameter(torch.zeros(()))
        self.scorer = nn.Conv2d(c*3,3,1) if kind != 'uniform_gap' else None
        if self.scorer is not None:
            nn.init.zeros_(self.scorer.weight); nn.init.zeros_(self.scorer.bias)
        if kind != 'asff':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(9042)
                self.global_value = nn.Conv2d(channels[2],c,1,bias=False)
                self.global_output = nn.Conv2d(c,c,1,bias=False)
            self.context_scale = nn.Parameter(torch.tensor(.1))

    def forward(self, features):
        p3,p4,p5 = features
        aligned = [F.interpolate(proj(x),size=p3.shape[-2:],mode='nearest')
                   for proj,x in zip(self.projections,features,strict=True)]
        weights = (self.scorer(torch.cat(aligned,1)).softmax(1) if self.scorer is not None
                   else p3.new_full((len(p3),3,*p3.shape[-2:]),1/3))
        fused = self.output(sum(weights[:,i:i+1]*x for i,x in enumerate(aligned)))
        context = None
        if self.kind != 'asff':
            # Both projections are linear. Compute on1x1 before broadcast.
            context = self.global_output(self.global_value(F.adaptive_avg_pool2d(p5,1)))
            fused = fused + self.context_scale * context
        result = p3 + self.alpha * fused
        with torch.no_grad():
            a=weights.detach()
            self.last_weights={'scale_mean':a.mean((0,2,3)).cpu().tolist(),
                'scale_std':a.std((0,2,3)).cpu().tolist(),
                'mean_entropy':float(-(a*a.clamp_min(1e-12).log()).sum(1).mean()),
                'residual_rms_ratio':float((self.alpha*fused).square().mean().sqrt()/
                    p3.square().mean().sqrt().clamp_min(1e-12))}
        return [result,p4,p5]


class LoggedPlain(NormalizedDetectionModel):
    def init_criterion(self): return DiagnosticLoss(self)


class LoggedFusion(FusionModel):
    def init_criterion(self): return DiagnosticLoss(self)
    def i9_diagnostics(self):
        b=self.i5_asff
        out={'residual_alpha':float(b.alpha.detach()),**getattr(b,'last_weights',{})}
        if b.scorer is not None:
            out['scorer_norm']=float(b.scorer.weight.detach().norm())
        if hasattr(b,'context_scale'):
            out['context_scale']=float(b.context_scale.detach())
            out['global_value_norm']=float(b.global_value.weight.detach().norm())
        return out


def build_model(cfg,nc,channels,identifier,verbose=False):
    from final8_data import config
    kind=config()['modules'][identifier]
    if kind=='plain':
        model=LoggedPlain(cfg,nc=nc,ch=channels,verbose=verbose)
    else:
        model=DetectionModel(cfg,nc=nc,ch=channels,verbose=verbose)
        outputs=[model.model[i].cv2.conv.out_channels for i in (16,19,22)]
        assert model.yaml['scale']=='l' and outputs==[256,512,512]
        model.__class__=LoggedFusion
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1042)
            model.i5_asff=FinalFusion(outputs,kind)
    model.input_mean,model.input_std=0.,1.
    return model
