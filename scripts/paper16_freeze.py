"""Freeze isolated source/assets and approve only verified real640 debug arms."""
import argparse
import ast
from datetime import datetime,timezone
import json
import tarfile
from amia_checkpoint import write_json
from amia_data import META,SPLITS
from paper16_data import ROOT,CONFIG,config,directory,digest,subset_path


def source_files():
    pending=list(ROOT.glob('scripts/paper16_*.py'))+list(ROOT.glob('scripts/swanlab_paper16*.py'))
    found=set()
    while pending:
        path=pending.pop()
        if path in found:continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names=([node.module] if isinstance(node,ast.ImportFrom) else
                   [x.name for x in node.names] if isinstance(node,ast.Import) else [])
            for name in names:
                if name:
                    target=ROOT/'scripts'/(name.split('.')[0]+'.py')
                    if target.is_file() and target not in found:pending.append(target)
    return sorted(found|{CONFIG,ROOT/'configs/architectures/yolo26l.yaml',ROOT/'scripts/env_inspire.sh',ROOT/'configs/architectures/yolo26s.yaml'})


def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=tuple(config()['experiments']))
    p.add_argument('--tag',default='p0');a=p.parse_args()
    cfg,d=config(),directory();cpu=json.loads((d/'cpu-preflight.json').read_text())
    assert cpu['passed'] and cpu['config_sha256']==digest(CONFIG)
    if a.arm:
        frozen=json.loads((d/'cpu-approved.json').read_text())
        for path,checksum in {**frozen['code_sha256'],**frozen['asset_sha256']}.items():
            assert digest(ROOT/path)==checksum,path
        run=ROOT/'models/yolo26/runs'/f"{cfg['campaign']}-{a.tag}-{a.arm}"
        resolved=json.loads((run/'resolved.json').read_text())
        done=json.loads((run/'completion.json').read_text())
        restored=json.loads((run/'fresh-process-state-check.json').read_text())
        best=json.loads((run/'best_model.json').read_text())
        costs=[json.loads(x) for x in (run/'costs.jsonl').read_text().splitlines()]
        assert (run/'COMPLETE').exists() and done['probe'] and done['epochs']==3
        assert restored['passed'] and restored['single_optimizer_step_verified']
        assert resolved['initial_state_sha256']==cpu['initial_state_sha256'][a.arm]
        assert (resolved['train_images'],resolved['val_images'])==(64,64)
        assert resolved['args']['epochs']==160 and resolved['args']['batch']==8
        assert resolved['args']['imgsz']==640 and resolved['args']['amp'] is False
        assert best['saved_checkpoint_revalidated'] and best['checkpoint_sha256']==digest(run/'weights/best.pt')
        assert [x['epoch'] for x in costs]==[1,2,3]
        assert all(x['model_parameters_changed'] and x['ema_updates']>0 and x['accumulate']==8 for x in costs)
        for e,row in enumerate(costs,1):
            mult=e/5 if cfg['schedule'][a.arm]['warmup'] else 1.
            assert row['criterion_updates']==e and all(abs(lr-.005*mult)<1e-10 or abs(lr-.015*mult)<1e-10 for lr in row['lr_groups']),row['lr_groups']
        if cfg['modules'][a.arm]!='plain':
            assert costs[-1]['module_diagnostics']['residual_alpha']!=0
        write_json(d/'gpu-approved'/(a.arm+'.json'),{'passed':True,'tag':a.tag,
            'config_sha256':digest(CONFIG),'initial_state_sha256':resolved['initial_state_sha256'],
            'completion':done,'restore':restored,'costs':costs,
            'peak_allocated_GiB':max(x['peak_allocated_GiB'] for x in costs)})
        print('GPU_ARM_APPROVED',a.arm,flush=True);return
    target=d/'cpu-approved.json'
    if target.exists():raise FileExistsError(target)
    files=source_files();runtime=ROOT/'models/yolo26/.runtime/ultralytics'
    assets=[subset_path(),ROOT/cfg['pretraining']['weight'],ROOT/cfg['pretraining']['provenance'],*runtime.rglob('*.py'),runtime/'cfg/default.yaml',
        *[META/n for n in ('train.csv','img_size.csv','sample_submission.csv')],
        *[SPLITS/(n+'_ids.csv') for n in ('train','val','test')]]
    with tarfile.open(d/'frozen-source.tar.gz','w:gz') as t:
        for path in files:t.add(path,arcname=str(path.relative_to(ROOT)))
    write_json(target,{'approved_utc':datetime.now(timezone.utc).isoformat(),
        'config_sha256':digest(CONFIG),'subset_sha256':digest(subset_path()),
        'initial_state_sha256':cpu['initial_state_sha256'],
        'code_sha256':{str(p.relative_to(ROOT)):digest(p) for p in files},
        'asset_sha256':{str(p.relative_to(ROOT)):digest(p) for p in assets},
        'probe_difference':cfg['implementation']['probe_difference'],
        'frozen_source_sha256':digest(d/'frozen-source.tar.gz')})
    print('CPU_SOURCE_FROZEN',flush=True)


if __name__=='__main__':main()
