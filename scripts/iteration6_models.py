"""Normalize once inside the model so train, EMA, val and reload share the operation."""
from ultralytics.nn.tasks import DetectionModel
class NormalizedDetectionModel(DetectionModel):
    input_mean=0.
    input_std=1.
    def predict(self,x,*args,**kwargs):
        if self.input_mean!=0. or self.input_std!=1.:
            x=(x-self.input_mean)/self.input_std
        return super().predict(x,*args,**kwargs)
def build_model(cfg,nc,ch,identifier,verbose=True):
    from iteration6_data import normalization
    model=NormalizedDetectionModel(cfg,ch=ch,nc=nc,verbose=verbose)
    model.input_mean,model.input_std=normalization(identifier)
    model.normalization_experiment=identifier
    return model
