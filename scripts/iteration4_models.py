"""I4 modules use the pinned architecture; no external or trained initialization."""
import torch
from torch import nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.tal import make_anchors

class ResidualBranch(nn.Module):
    def __init__(self,channels,variant,shallow_channels=None):
        super().__init__(); self.variant=variant; c=channels
        self.alpha=nn.Parameter(torch.zeros(()))
        if variant=='E404': self.fuse=nn.Sequential(nn.Conv2d(c,c*3//2,1,bias=False),nn.SiLU(),nn.Conv2d(c*3//2,c,1,bias=False))
        elif variant=='E405': self.fuse=nn.Conv2d(c*3,c,1,bias=False)
        else:
            self.project=nn.Conv2d(shallow_channels,c,1,bias=False)
            self.fuse=nn.Conv2d(c*2,c,1,bias=False)
        self.norm=nn.GroupNorm(1,c);self.activation=nn.SiLU()
    def forward(self,x,shallow,context):
        b,c,h,w=x.shape
        if self.variant in ('E404','E405'):
            if context is None:
                context=x.new_tensor([.5,0,0,1,1,1]).repeat(b,1)
            cx,x0,y0,x1,y1,enabled=context.to(x).unbind(1)
            yy,xx=torch.meshgrid((torch.arange(h,device=x.device,dtype=x.dtype)+.5)/h,(torch.arange(w,device=x.device,dtype=x.dtype)+.5)/w,indexing='ij')
            xm=2*cx[:,None,None]-xx
            valid=(xx>=x0[:,None,None])&(xx<=x1[:,None,None])&(xm>=x0[:,None,None])&(xm<=x1[:,None,None])&(yy>=y0[:,None,None])&(yy<=y1[:,None,None])
            mask=valid[:,None].to(x)*enabled[:,None,None,None]
            if self.variant=='E405':
                grid=torch.stack((2*xm-1,(2*yy-1).expand(b,-1,-1)),dim=-1)
                # nearest gather avoids nondeterministic CUDA grid_sample backward.
                ix=(xm*w-.5).round().long().clamp(0,w-1)
                mirror=x.gather(3,ix[:,None].expand(-1,c,-1,-1))
                z=self.fuse(torch.cat((x,mirror,(x-mirror).abs()),1))
            else:z=self.fuse(x)
            return x+self.alpha*mask*self.activation(self.norm(z))
        source=shallow if self.variant=='E410' else x
        source=F.adaptive_avg_pool2d(F.normalize(source,p=2,dim=1,eps=1e-6),x.shape[2:])
        z=self.fuse(torch.cat((x,self.project(source)),1))
        return x+self.alpha*self.activation(self.norm(z))

class WeightedDetectionLoss(v8DetectionLoss):
    def get_assigned_targets_and_loss(self,preds,batch):
        # Delegate matching and classification to the pinned implementation. Recompute only regression.
        assigned,loss,detached=super().get_assigned_targets_and_loss(preds,batch)
        if 'i4_weights' not in batch:return assigned,loss,detached
        fg,idx,target_boxes,anchors,strides=assigned
        if not fg.any():return assigned,loss,detached
        values=batch['i4_weights'].to(self.device).flatten()
        gt=self.preprocess(torch.cat((batch['batch_idx'].view(-1,1),torch.zeros_like(batch['cls']),batch['bboxes']),1).to(self.device),len(preds['scores']),torch.ones(4,device=self.device))
        weights=values.new_ones(gt.shape[:2])
        for i in range(len(weights)):
            selected=values[batch['batch_idx'].long()==i];weights[i,:len(selected)]=selected
        assigned_weights=weights.gather(1,idx.clamp_min(0))
        # Capture exactly the scores and denominator produced by the unchanged assigner.
        scores=self._i4_scores
        pd=preds['boxes'].permute(0,2,1).contiguous();pb=self.bbox_decode(anchors,pd)
        imgsz=torch.tensor(preds['feats'][0].shape[2:],device=self.device,dtype=pd.dtype)*self.stride[0]
        a,b=self.bbox_loss(pd,pb,anchors,target_boxes/strides,scores*assigned_weights[...,None],max(scores.sum(),1),fg,imgsz,strides)
        loss[0]=a*self.hyp.box;loss[2]=b*self.hyp.dfl
        return assigned,loss,loss.detach()
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        original=self.assigner
        self.assigner=CaptureAssigner(original,self)

class CaptureAssigner:
    def __init__(self,original,owner):self.original=original;self.owner=owner
    def __call__(self,*args,**kwargs):
        result=self.original(*args,**kwargs);self.owner._i4_scores=result[2];return result

class I4Model(DetectionModel):
    def _predict_once(self,x,profile=False,visualize=False,embed=None):
        if profile or visualize or embed: raise ValueError('I4 explicit forward does not support profiling/embedding flags')
        y=[];shallow=None;global_features=None
        for m in self.model:
            if m.f != -1:x=y[m.f] if isinstance(m.f,int) else [x if j==-1 else y[j] for j in m.f]
            x=m(x)
            if m.i==2:shallow=x
            if m.i==10:global_features=x
            if m.i==16 and hasattr(self,'i4_branch'):x=self.i4_branch(x,shallow,getattr(self,'i4_context',None))
            y.append(x if m.i in self.save else None)
        if hasattr(self,'i4_head'):
            self.i4_logits=self.i4_head(global_features.mean((2,3)))
            self.i4_probabilities=self.i4_logits.detach().sigmoid()
        return x
    def init_criterion(self):
        return E2ELoss(self,loss_fn=WeightedDetectionLoss) if getattr(self,'i4_variant','') in ('E411','E412') else super().init_criterion()
    def loss(self,batch,preds=None):
        self.i4_context=batch.get('i4_context') if preds is None else None
        try:
            loss,items=super().loss(batch,preds)
            if self.training and hasattr(self,'i4_head') and preds is None and 'i4_q' in batch:
                q=batch['i4_q'].to(loss);mask=batch['i4_mask'].to(loss)
                if self.i4_variant=='E402':q=(q>0).to(q)
                aux=(F.binary_cross_entropy_with_logits(self.i4_logits,q,reduction='none')*mask).sum()/mask.sum().clamp_min(1)
                # Native loss is a 3-vector whose sum is backpropagated and already multiplied by batch size.
                loss=loss.clone();loss[1]=loss[1]+.1*aux*len(batch['img'])
                self.i4_last_aux=float(aux.detach());self.i4_valid_entries=float(mask.sum())
            return loss,items
        finally:self.i4_context=None;self.i4_logits=None

def build_model(cfg,nc,channels,variant,verbose=False):
    model=DetectionModel(cfg,nc=nc,ch=channels,verbose=verbose)
    model.__class__=I4Model;model.i4_variant=variant;model.i4_context=None
    c=model.model[16].cv2.conv.out_channels
    p2=model.model[2].cv2.conv.out_channels
    p5=model.model[10].cv2.conv.out_channels
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1042)
        if variant in ('E402','E403'):model.i4_head=nn.Linear(p5,14)
        if variant in ('E404','E405','E409','E410'):
            if variant in ('E409','E410') and p2!=c:raise ValueError('Matched shallow controls require equal P2/P3 channels')
            model.i4_branch=ResidualBranch(c,variant,p2)
    return model
