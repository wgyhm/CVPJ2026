"""Optional optimizer-step warmup, flat + cosine schedule, retaining each optimizer group multiplier."""
import math

def factor(epoch, flat_epochs, total_epochs, final_ratio):
    # LambdaLR(0) and training epoch 1 both retain the peak. Epoch 200 hits the floor.
    progress=min(max((epoch+1-flat_epochs)/(total_epochs-flat_epochs),0.),1.)
    return final_ratio+(1-final_ratio)*(1+math.cos(math.pi*progress))/2

class FlatCosineMixin:
    def _setup_scheduler(self):
        from torch.optim.lr_scheduler import LambdaLR
        from paper16_data import config
        schedule=config()['schedule'][self.lr_experiment]
        assert self.args.warmup_epochs==0 and self.args.momentum==.9
        self.paper16_warm=schedule['warmup']
        self.lf=lambda epoch:factor(epoch,schedule['flat_epochs'],self.epochs,self.args.lrf)
        self.scheduler=LambdaLR(self.optimizer,lr_lambda=self.lf)

    def optimizer_step(self):
        from paper16_data import config
        warm=self.paper16_warm
        if self.epoch<warm:
            steps=warm*len(self.train_loader)//self.accumulate
            mult=min((self.ema.updates+1)/steps,1.)
            for g in self.optimizer.param_groups:
                g['lr']=g['initial_lr']*mult
        return super().optimizer_step()
