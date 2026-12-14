"""Idempotent launch of one approved host's eight frozen independent workflows."""
from pathlib import Path
import sys, subprocess, os, json, time, fcntl
from paper16_data import directory, config, digest, CONFIG, ROOT
from amia_checkpoint import write_json
from paper16_probe import free

def read(p):
    return json.loads(p.read_text())

def main():
    host=sys.argv[1]
    cfg=config()
    d=directory()
    arms={n:g for n,(h,g) in cfg['placement'].items() if h==host}
    assert sorted(arms.values())==list(range(8))
    lock=(d/f'{host}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    state=d/f'{host}-launch.json'
    launched=read(state) if state.exists() else {}
    if len(launched)==8:
        print('ALREADY_DISPATCHED',host,list(launched));return
    assert os.access(d,os.W_OK) and ROOT.resolve()==Path.cwd().resolve()
    freeze=read(d/'cpu-approved.json')
    assert freeze['config_sha256']==digest(CONFIG)
    for path,h in freeze['code_sha256'].items():assert digest(ROOT/path)==h,path
    assert len(read(d/'replay.json'))==2
    for n in arms:
        evidence=read(d/'gpu-approved'/f'{n}.json')
        assert evidence['passed'] and evidence['config_sha256']==digest(CONFIG)
        assert evidence['restore']['parameters_updated_after_restore']
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid','--format=csv,noheader'],text=True).splitlines()
    assert len(rows)==8 and all('L40S' in x for x in rows)
    for n,g in arms.items():
        if n in launched:continue
        assert not (d/f'{n}-state.json').exists()
        assert free(g),(n,g,'busy')
    for n,g in arms.items():
        if n in launched:continue
        with (d/f'{n}-workflow.log').open('x') as log:
            proc=subprocess.Popen([sys.executable,'-B','-u','scripts/paper16_workflow.py',n,'--device',str(g),'--host',host],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        launched[n]=dict(pid=proc.pid,host=host,gpu=g,started=time.time(),inventory=rows[g])
        write_json(state,launched)
    print('DISPATCHED',host,list(launched))

if __name__=='__main__':main()

