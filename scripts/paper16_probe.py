"""Finite smoke on an actually free authorized GPU; full-state restore in a new process."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
from paper16_data import ROOT,config,directory


def free(device):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used',
        '--format=csv,noheader,nounits'],text=True).splitlines()
    busy=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid',
        '--format=csv,noheader'],text=True).splitlines())
    for row in rows:
        index,uuid,memory=row.split(', ')
        if index==str(device):return uuid not in busy and int(memory)<512
    return False


def main():
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=tuple(config()['experiments']))
    p.add_argument('--device',required=True);p.add_argument('--host',required=True)
    p.add_argument('--tag',default='p0');p.add_argument('--timing',action='store_true')
    a=p.parse_args();d=directory();d.mkdir(parents=True,exist_ok=True)
    lease=(ROOT/'experiments'/f'{a.host}-gpu{a.device}.lock').open('a')
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not free(a.device):raise RuntimeError('GPU became busy; do not interfere with another task')
    for name in a.groups:
        run=ROOT/'models/yolo26/runs'/f"{config()['campaign']}-{a.tag}-{name}"
        if run.exists():raise FileExistsError(f'Preserve prior debug evidence: {run}')
        if not free(a.device):raise RuntimeError('GPU became busy before next smoke')
        command=[sys.executable,'-u','-B','scripts/paper16_train.py',name,'--device',a.device,
            '--probe','--tag',a.tag]
        if a.timing:command+=['--probe-full','--probe-epochs','1']
        with (d/f'{a.tag}-{name}.log').open('x') as stream:
            subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        with (d/f'{a.tag}-{name}-restore.log').open('x') as stream:
            subprocess.run([sys.executable,'-u','-B','scripts/paper16_restore_check.py',name,
                '--device',a.device,'--tag',a.tag],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('PROBE_AND_RESTORE_OK',name,a.tag,flush=True)


if __name__=='__main__':main()
