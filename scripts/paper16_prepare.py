"""CPU checks on real sources, five arms, paired initialization and loss."""
from copy import deepcopy
import csv
import hashlib
import json
import random
from pathlib import Path
from PIL import Image
from amia_data import Dataset,ROOT,SPLITS,META,NAMES,NORMAL,check_images,image_dir,prepare
from amia_checkpoint import write_json
from paper16_data import config,directory,subset_path,load_subset,digest,CONFIG,model_task


def main():
    cfg,d=config(),directory();d.mkdir(parents=True,exist_ok=True)
    data=Dataset.load()
    record={'ids':data.ids,'source_sha256':{s:digest(SPLITS/f'{s}_ids.csv') for s in ('train','val','test')},
        'metadata_sha256':{n:digest(META/n) for n in ('train.csv','img_size.csv','sample_submission.csv')}}
    if subset_path().exists():assert json.loads(subset_path().read_text())==record
    else:write_json(subset_path(),record)
    data=load_subset()
    for split in ('train','val','test'):
        check_images(split,data.ids[split])
        for name in data.ids[split][:4]:
            with Image.open(image_dir(split)/(name+'.png')) as im:
                im.load();assert im.size==(1024,1024)
    task=model_task('E1200')
    from amia_model_task import load_detector
    assert not load_detector(task.checkpoint,task).ckpt
    import numpy as np
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import YAML
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.utils.loss import E2ELoss
    from smoke_amia_lifecycle import select_smoke_ids
    from iteration3_augment import clean_transforms,transform_inventory
    from paper16_models import build_model,DiagnosticLoss
    from paper16_augment import attach,candidates,brighten,source_parameters
    from paper16_train import state_hash
    from paper16_schedule import factor
    from iteration1_submission import validate_csv
    torch.set_num_threads(3)
    small=deepcopy(data)
    for split in ('train','val'):small.ids[split]=select_smoke_ids(data,split,64)
    prepared=prepare(small,task.prepared/cfg['campaign']/'cpu-check')
    hashes,base_hashes,pixels,targets,reports={},{},{},{},{}
    reference=None
    for name in cfg['experiments']:
        options={**cfg['base'],**cfg['experiments'][name]}
        settings=get_cfg(overrides=options)
        ds=YOLODataset(img_path=str(prepared.parent/'train.txt'),imgsz=640,batch_size=8,
            augment=True,hyp=deepcopy(settings),data=YAML.load(str(prepared)),cache=False)
        clean_transforms(ds.transforms);attach(ds,name,[1,options['mosaic']],'cpu-check')
        ih,th=hashlib.sha256(),hashlib.sha256();samples=[];source_stats=np.zeros(5)
        random.seed(123);np.random.seed(123);torch.manual_seed(123)
        for i in range(12):
            sample=ds[i]
            assert tuple(sample['img'].shape)==(3,640,640)
            assert sample['cls'].ndim==2 and sample['cls'].shape[1]==1
            assert np.isfinite(sample['bboxes'].numpy()).all()
            assert np.array_equal(sample['img'][0].numpy(),sample['img'][1].numpy())
            source_stats+=sample['paper16_source_stats'].numpy()
            ih.update(sample['img'].numpy().tobytes())
            for key in ('cls','bboxes'):th.update(sample[key].numpy().tobytes())
            if len(samples)<2 and len(sample['cls']):samples.append(sample)
        assert len(samples)==2 and source_stats[0]>=12
        assert bool(source_stats[1])==bool(source_stats[2])==cfg['factors'][name]['source_flip']
        batch=ds.collate_fn(samples)
        batch['img']=torch.nn.functional.interpolate(batch['img'].float()/255,size=(128,128))
        pixels[name],targets[name]=ih.hexdigest(),th.hexdigest()
        torch.manual_seed(42);model=build_model(str(task.checkpoint),14,3,name)
        model.args=deepcopy(settings);model.names=dict(enumerate(NAMES))
        hashes[name]=state_hash(model)
        base_hashes[name]=hashlib.sha256(b''.join(k.encode()+v.numpy().tobytes()
            for k,v in model.state_dict().items() if k.startswith('model.'))).hexdigest()
        current=model.state_dict()
        if name=='E1216':reference={k:v.clone() for k,v in current.items()}
        if name not in ('E1204','E1210'):
            for k,v in reference.items():
                kk=k
                if cfg['factors'][name]['p2']:
                    import re
                    kk=re.sub(r'^(model\.23\.(?:one2one_)?cv[23]\.)([012])\.',lambda m:m[1]+str(int(m[2])+1)+'.',k)
                assert torch.equal(current[kk],v),(name,k,kk)
        print('INIT',name,model.paper16_init['kind'],flush=True)
        if hasattr(model,'i5_asff'):
            block=model.i5_asff
            feats=[torch.randn(2,c,s,s) for c,s in [(256,16),(512,8),(512,4)]]
            out=block(feats)
            assert all(torch.equal(x,y) for x,y in zip(out,feats))
            if hasattr(block,'global_value'):
                pooled=block.global_value(torch.nn.functional.adaptive_avg_pool2d(feats[2],1))
                z1=block.global_output(pooled).expand(-1,-1,16,16)
                z2=block.global_output(pooled.expand(-1,-1,16,16))
                assert torch.allclose(z1,z2,atol=1e-6,rtol=1e-5)
            block.alpha.data.fill_(.2)
        model.train();preds=model(batch['img'])
        normal=E2ELoss(model);logged=DiagnosticLoss(model)
        assert model.stride.tolist()==([4,8,16,32] if hasattr(model,'p2') else [8,16,32])
        assert [v.shape[-1] for v in preds['one2one']['feats']]==[128//int(i) for i in model.stride]
        for loss in (normal.one2many,normal.one2one):
            loss.assigner.stride=[8,16,32]
        a,ia=normal(preds,batch);b,ib=logged(preds,batch)
        assert torch.equal(a,b) and torch.equal(ia,ib)
        before=state_hash(model);opt=torch.optim.SGD(model.parameters(),lr=.005,momentum=.9)
        b.sum().backward()
        if hasattr(model,'p2'):assert model.p2.detail.weight.grad.abs().sum()>0
        opt.step();assert state_hash(model)!=before
        reports[name]={'native_loss_exact':True,'cpu128_real_data_update':True,
            'source_stats':source_stats.tolist(),'transform_inventory':transform_inventory(ds.transforms),
            'initial_state_sha256':hashes[name]}
        if name=='E1216':prepare(data,task.prepared/cfg['campaign']/'full-data')
        print('CPU_ARM_OK',name,flush=True)
        del model,preds,a,b,opt,ds,samples,batch
    assert len({hashes[n] for n in hashes if n not in ('E1201','E1216','E1202','E1203','E1204','E1210')})==1
    assert hashes['E1201']==hashes['E1216'] and hashes['E1210']!=hashes['E1211']
    assert pixels['E1205']==pixels['E1215']==pixels['E1216']
    for values in (targets,pixels):
        assert len({values[n] for n in ('E1200','E1201','E1202','E1203','E1204','E1210','E1211')})==1
    from paper16_soft import selftest
    selftest()
    assert not candidates(np.array([[0,0,5,10]],float),np.array([100.]),.5)[0][0]
    assert candidates(np.array([[0,0,5.01,10]],float),np.array([100.]),.5)[0][0]
    x=np.repeat(np.array([[0,100,255]],dtype=np.uint8)[...,None],3,2)
    assert np.array_equal(brighten(x,1.)[0],x)
    assert source_parameters(42,1,0,1,2)==source_parameters(42,1,0,1,2)
    rates=[.005*factor(e,100,160,.02) for e in range(160)]
    assert rates[:100]==[.005]*100 and rates[100]<.005 and abs(rates[-1]-.0001)<1e-12
    dummy=d/'cpu-submission-format-only.csv'
    with dummy.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['image_id','PredictionString']);w.writerows((i,NORMAL) for i in data.ids['test'])
    assert validate_csv(dummy,data)['rows']==6427
    write_json(d/'cpu-preflight.json',{'passed':True,'config_sha256':digest(CONFIG),
        'subset_sha256':digest(subset_path()),'train_images':6858,'val_images':1715,'test_images':6427,
        'initial_state_sha256':hashes,'common_initial_state_sha256':base_hashes,
        'pixel_hashes':pixels,'target_hashes':targets,'arms':reports,
        'source_pairing_verified':True,'schedule_boundary_verified':True,
        'csv_format_only_not_for_submission':str(dummy.relative_to(ROOT))})
    print('CPU_PREFLIGHT_OK',flush=True)


if __name__=='__main__':main()
