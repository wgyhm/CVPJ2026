"""Fresh-process FP32 state restoration plus one real optimizer update, debug only."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random

from amia_data import ROOT
from amia_checkpoint import write_json
from amia_model_task import TASKS, load_detector
from amia_resume import assert_state_equal
from paper16_data import CONFIG, digest
from paper16_train import state_hash


def main():
    p=argparse.ArgumentParser()
    p.add_argument('experiment'); p.add_argument('--device',required=True); p.add_argument('--tag',default='p0')
    args=p.parse_args()
    config=json.loads(CONFIG.read_text())
    from paper16_data import model_task
    task=model_task(args.experiment)
    run=task.runs/f"{config['campaign']}-{args.tag}-{args.experiment}"
    state_path=run/'weights/full-state.pt'
    marker=json.loads((run/'weights/full-state-complete.json').read_text())
    assert digest(state_path)==marker['sha256']
    detector=load_detector(task.checkpoint,task)
    import torch
    import numpy as np
    state=torch.load(state_path,map_location='cpu',weights_only=False)
    assert state['paper16_identity']['run']==run.name and state['paper16_identity']['config_sha256']==digest(CONFIG)
    saved=json.loads((run/'resolved.json').read_text())
    options={**config['base'],**config['experiments'][args.experiment],'data':saved['args']['data'],'device':args.device,'workers':0,
             'project':str(task.runs),'name':run.name+'-state-check','model':str(task.checkpoint)}
    checkdir=task.runs/options['name']
    if checkdir.exists():
        raise FileExistsError(checkdir)
    from iteration3_augment import clean_transforms
    from paper16_schedule import FlatCosineMixin, factor
    class RestoreTrainer(FlatCosineMixin, detector.task_map['detect']['trainer']):
        lr_experiment = args.experiment
        def get_model(self,cfg=None,weights=None,verbose=True):
            if weights is not None:raise ValueError('No trained initialization')
            from paper16_models import build_model
            return build_model(cfg,self.data['nc'],self.data['channels'],args.experiment,verbose)

        def build_dataset(self, img_path, mode='val', batch=None):
            dataset=super().build_dataset(img_path,mode,batch)
            if mode=='train': clean_transforms(dataset.transforms)
            if mode=='train':
                from paper16_augment import attach
                attach(dataset,args.experiment,[state['epoch']+2,options['mosaic']],'restore-'+args.tag)
            return dataset
        def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
            return super().get_dataloader(dataset_path,8 if mode=='val' else batch_size,rank,mode)
    trainer=RestoreTrainer(overrides=options)
    trainer._setup_train()
    from paper16_data import normalization
    assert (trainer.model.input_mean,trainer.model.input_std)==normalization(args.experiment)
    trainer.model.load_state_dict(state['model'])
    for name,param in trainer.model.named_parameters():
        grad=state['gradients'].get(name)
        param.grad=None if grad is None else grad.to(trainer.device).clone()
    trainer.optimizer.load_state_dict(state['optimizer'])
    trainer.ema.ema.load_state_dict(state['ema'])
    trainer.ema.updates=state['ema_updates']
    trainer.scheduler.load_state_dict(state['scheduler'])
    trainer.scaler.load_state_dict(state['scaler'])
    for label, actual in [('model',trainer.model.state_dict()),('optimizer',trainer.optimizer.state_dict()),('ema',trainer.ema.ema.state_dict()),('scheduler',trainer.scheduler.state_dict())]:
        assert_state_equal(actual,state[label],label)
    trainer.model.criterion=trainer.model.init_criterion()
    for _ in range(state['epoch']+1):
        if hasattr(trainer.model.criterion,'update'):
            trainer.model.criterion.update()
    for k in ('updates','o2m','o2o'):
        assert getattr(trainer.model.criterion,k)==state['criterion_state'][k]
    assert trainer.model.criterion.one2one.hyp.epochs==160
    schedule=config['schedule'][args.experiment]
    trainer.scheduler.step()
    expected=factor(state['epoch']+1,schedule['flat_epochs'],160,options['lrf'])
    assert all(abs(g['lr']-g['initial_lr']*expected)<1e-12 for g in trainer.optimizer.param_groups)
    trainer.epoch=state['epoch']+1
    trainer.start_epoch=trainer.epoch
    random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
    trainer.train_loader.generator.set_state(state['loader_generator'])
    old=state_hash(trainer.model)
    trainer.model.train()
    before_updates=trainer.ema.updates
    start_ni=(state['epoch']+1)*len(trainer.train_loader)
    last_opt_step=state['last_opt_step']
    assert 0 <= start_ni-last_opt_step-1 < trainer.accumulate
    for name,param in trainer.model.named_parameters():
        if name in state['gradients']:
            assert torch.equal(param.grad.cpu(),state['gradients'][name])
    iterator=iter(trainer.train_loader)
    batches_to_step=trainer.accumulate-(start_ni-last_opt_step-1)
    for i in range(batches_to_step):
        batch=trainer.preprocess_batch(next(iterator))
        loss,_=trainer.model(batch)
        assert torch.isfinite(loss).all()
        trainer.scaler.scale(loss.sum()).backward()
        if start_ni+i-last_opt_step >= trainer.accumulate:
            trainer.optimizer_step()
        else:
            assert trainer.ema.updates==before_updates
    assert trainer.ema.updates==before_updates+1
    assert state_hash(trainer.model)!=old
    if schedule['warmup']:
        mult=(before_updates+1)/(5*len(trainer.train_loader)//trainer.accumulate)
        assert all(abs(g['lr']-g['initial_lr']*mult)<1e-12 for g in trainer.optimizer.param_groups)
    # Exercise plateau/decay boundary and endpoint on restored optimizer without changing model weights.
    import math
    for e in [schedule['flat_epochs']-1,schedule['flat_epochs'],159]:
        trainer.scheduler.step(e)
        expected=factor(e,schedule['flat_epochs'],160,options['lrf'])
        assert all(math.isclose(g['lr'],g['initial_lr']*expected,rel_tol=1e-12) for g in trainer.optimizer.param_groups)
    write_json(run/'fresh-process-state-check.json',{'passed':True,'model_exact':True,'optimizer_exact':True,
        'ema_exact':True,'scheduler_exact':True,'rng_restored':True,'parameters_updated_after_restore':True,
        'source_sha256':marker['sha256'],'source_epoch':state['epoch']+1,
        'pending_gradients_restored':True,'accumulation_batches_to_next_step':batches_to_step,
        'single_optimizer_step_verified':True,
        'schedule_boundary_and_endpoint_verified':True,'scope':'Same debug experiment restored. Data-worker replay is not claimed bitwise identical.'})
    print('RESTORE_OK '+args.experiment,flush=True)

if __name__=='__main__': main()
