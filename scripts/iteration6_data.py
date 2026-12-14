"""Reuse the exact I3 split and I4 E401 fused labels; train-only scalar statistics."""
import json
from copy import deepcopy
from amia_data import ROOT
from iteration3_data import digest, load_subset, subset_path
CONFIG=ROOT/'configs/yolo26-iteration6.json'
FUSION=ROOT/'experiments/iteration4-cvpj2-train30-e200-20261208/metadata.json'
def config():return json.loads(CONFIG.read_text())
def directory():return ROOT/'experiments'/config()['campaign']
def normalization(identifier):
    s=json.loads((directory()/'normalization.json').read_text())
    if s['subset_sha256']!=digest(subset_path()):raise ValueError('Normalization subset changed')
    return (s['mean'],s['std']) if identifier=='E309' else (0.,1.)
def training_data(data,identifier):
    result=deepcopy(data)
    if identifier=='E309':
        meta=json.loads(FUSION.read_text())
        for i in result.ids['train']:result.boxes[i]=[(c,tuple(b)) for c,b in meta[i]['fused']]
    return result
