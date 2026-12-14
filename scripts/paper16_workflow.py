"""One independent worker per GPU with a shared status view for the CPU relays."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from amia_checkpoint import write_json
from paper16_data import ROOT,config,directory,digest,CONFIG
from paper16_probe import free


def main():
    cfg,d=config(),directory()
    ids=list(cfg['experiments'])
    parser=argparse.ArgumentParser()
    parser.add_argument('experiment',choices=ids)
    parser.add_argument('--device',required=True,type=int)
    parser.add_argument('--host',required=True)
    a=parser.parse_args()
    name=a.experiment
    gpu=a.device
    path=d/f'{name}-state.json'
    lease=(ROOT/'experiments'/f'{a.host}-gpu{gpu}.lock').open('a')
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if path.exists():raise FileExistsError(path)
    logs=ROOT/'models/yolo26/logs'/cfg['campaign']
    logs.mkdir(parents=True,exist_ok=True)
    run=ROOT/'models/yolo26/runs'/f"{cfg['campaign']}-{name}"
    def publish(phase,**kwargs):
        row=dict(experiment=name,gpu=gpu,host=a.host,pid=os.getpid(),updated=time.time(),phase=phase,**kwargs)
        with (d/'publish.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            write_json(path,row)
            state={'completed':[],'running':[],'failed':[],'pending':[]}
            for i in ids:
                f=d/f'{i}-state.json'
                if not f.exists():
                    state['pending'].append(i)
                    continue
                item=json.loads(f.read_text())
                k={'complete':'completed','failed':'failed'}.get(item['phase'],'running')
                state[k].append(item)
            write_json(d/'queue-state.json',state)
    try:
        assert free(gpu)
        assert json.loads((d/'gpu-approved'/f'{name}.json').read_text())['config_sha256']==digest(CONFIG)
        for script,log in [('train',logs/f'{name}.console.log'),('export',d/f'test-{name}.log')]:
            with log.open('x') as stream:
                proc=subprocess.Popen([sys.executable,'-u','-B',f'scripts/paper16_{script}.py',
                    name,'--device',str(gpu)],cwd=ROOT,stdin=subprocess.DEVNULL,
                    stdout=stream,stderr=subprocess.STDOUT)
                publish(script,child=proc.pid)
                rc=proc.wait()
                if rc:raise RuntimeError(f'{script} failed rc={rc}')
            if script=='train':
                assert (run/'COMPLETE').is_file()
                assert len((run/'costs.jsonl').read_text().splitlines())==160
                assert json.loads((run/'best_model.json').read_text())['saved_checkpoint_revalidated']
        manifest=ROOT/'outputs'/cfg['campaign']/name/'manifest.json'
        info=json.loads(manifest.read_text())
        assert info['submission']['rows']==6427 and info['source_saved_checkpoint_revalidated']
        assert digest(ROOT/info['csv'])==info['submission']['sha256']
        publish('complete',manifest_sha256=digest(manifest),test_verified=True,best_epoch=info['best_epoch'])
    except Exception as error:
        publish('failed',error=str(error))
        raise


if __name__=='__main__':main()
