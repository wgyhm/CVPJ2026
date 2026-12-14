"""Export test predictions directly from each previously verified selected best."""
import argparse
from datetime import datetime, timezone
import json
from types import SimpleNamespace

from amia_data import ROOT
from amia_checkpoint import write_json
from amia_model_task import TASKS, load_detector
from paper16_soft import predict
from paper16_data import load_subset, subset_path, digest, config
from iteration1_submission import validate_csv

CAMPAIGN = config()['campaign']
BASE = ROOT / 'outputs' / CAMPAIGN
RUNS = {name: f'{CAMPAIGN}-{name}' for name in config()['experiments']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=RUNS)
    parser.add_argument('--device', required=True)
    args = parser.parse_args()
    run = ROOT / 'models/yolo26/runs' / RUNS[args.experiment]
    best_path = run / 'best_model.json'
    best = json.loads(best_path.read_text())
    completion = json.loads((run / 'completion.json').read_text())
    weights = run / 'weights/best_soft.pt'
    if (not (run / 'COMPLETE').is_file() or completion['epochs'] != 160
            or not best['saved_checkpoint_revalidated']
            or digest(weights) != best['checkpoint_sha256']
            or digest(subset_path()) != best['subset_manifest_sha256']):
        raise ValueError('Completed training, best checkpoint or frozen data mismatch')
    history=[json.loads((run/'val'/f'epoch{e:03}.json').read_text()) for e in range(1,161)]
    assert [r['epoch'] for r in history]==list(range(1,161))
    assert max((r['score'],r['epoch']) for r in history)==(best['score'],best['epoch'])
    assert best['soft_nms_sigma']==.5 and not completion['probe']
    assert json.loads((run/'weights/full-state-complete.json').read_text())['epoch']==160
    output = BASE / args.experiment
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if (existing['checkpoint_sha256'] != digest(weights)
                or digest(ROOT / existing['csv']) != existing['submission']['sha256']):
            raise ValueError('Existing audited prediction changed')
        print('SUBMISSION_READY ' + json.dumps(existing), flush=True)
        return
    data = load_subset()
    if len(data.ids['val']) != best['images'] or len(data.ids['test']) != 6427:
        raise ValueError('Unexpected validation or test population')
    from paper16_data import model_task
    task = model_task(args.experiment)
    model = load_detector(weights, task)
    options = SimpleNamespace(imgsz=best['imgsz'], batch=best['selection_batch'],
                              device=args.device, conf=best['confidence'])
    csv_path = output / f'{args.experiment}-best-e{best["epoch"]:03d}.csv'
    print(f'PREDICTING {args.experiment} test_images=6427', flush=True)
    predict(model, data, 'test', csv_path, options, task)
    verified = validate_csv(csv_path, data)
    if digest(weights) != best['checkpoint_sha256']:
        raise ValueError('Checkpoint changed during inference')
    manifest = {'experiment': args.experiment, 'campaign': CAMPAIGN,
                'verified_utc': datetime.now(timezone.utc).isoformat(),
                'best_epoch': best['epoch'], 'best_val_mAP15': best['score'],
                'checkpoint': str(weights.relative_to(ROOT)), 'checkpoint_sha256': digest(weights),
                'source_best_metadata_sha256': digest(best_path),
                'subset_sha256': digest(subset_path()), 'selection_images': len(data.ids['val']),
                'imgsz': options.imgsz, 'inference_batch': options.batch, 'conf': options.conf,
                'max_det': 300, 'soft_nms_sigma':0.5, 'tta': False, 'precision': 'saved best EMA; FP32 inference',
                'source_saved_checkpoint_revalidated': best['saved_checkpoint_revalidated'],
                'val_recheck_performed': False,
                'val_recheck_reason': 'Training completion already reloaded best and revalidated it on the full1715 val; source hash checked here',
                'csv': str(csv_path.relative_to(ROOT)), 'submission': verified}
    write_json(manifest_path, manifest)
    print('SUBMISSION_READY ' + json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
