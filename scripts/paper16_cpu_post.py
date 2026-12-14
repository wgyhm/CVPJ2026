"""CPU-only, once-per-hash Kaggle submission queue; independent of GPU training."""
from datetime import datetime, timezone
import fcntl
import json
import subprocess
import sys
import time
from amia_checkpoint import write_json
from paper16_data import ROOT, config, load_subset, digest, directory
from iteration1_submission import validate_csv

COMPETITION = 'amia-public-challenge-2026'


def cli(*args):
    return subprocess.run([str(ROOT / 'scripts/kaggle.sh'), 'competitions', *args],
        cwd=ROOT, capture_output=True, text=True, timeout=400)


def listings():
    response = cli('submissions', COMPETITION, '--format', 'json', '--page-size', '200')
    if response.returncode:
        raise RuntimeError('Kaggle submission listing unavailable')
    return json.loads(response.stdout)


def message(identifier, manifest):
    return (f"CVPJ Paper16 YOLO26l Full6858 {identifier} epoch={manifest['best_epoch']} "
        f"val={manifest['best_val_mAP15']:.8f} SHA256={manifest['submission']['sha256']}")


def reconcile(records, description):
    found = [r for r in records if r.get('description') == description]
    if len(found) > 1:
        raise ValueError('Ambiguous duplicate Kaggle submissions')
    return found[0] if found else None


def process(identifier, data):
    folder = ROOT / 'outputs' / config()['campaign'] / identifier
    path = folder / 'manifest.json'
    status=directory()/f'{identifier}-state.json'
    if not path.exists() or not status.exists() or json.loads(status.read_text())['phase']!='complete':
        return {'state': 'waiting_for_verified_test'}
    manifest = json.loads(path.read_text())
    assert digest(path)==json.loads(status.read_text())['manifest_sha256']
    assert manifest['experiment']==identifier and manifest['soft_nms_sigma']==.5 and manifest['conf']==.017 and manifest['max_det']==300 and not manifest['tta']
    csv_path = ROOT / manifest['csv']
    if (not manifest['source_saved_checkpoint_revalidated']
            or digest(ROOT / manifest['checkpoint']) != manifest['checkpoint_sha256']
            or validate_csv(csv_path, data) != manifest['submission']):
        raise ValueError('Verified best checkpoint/test CSV changed')
    description = message(identifier, manifest)
    previous = reconcile(listings(), description)
    attempt = folder / 'kaggle-submit-attempt.json'
    if previous is None:
        if attempt.exists():
            return {'state': 'needs_attention', 'reason': 'Prior upload not found; automatic duplicate prohibited'}
        limits = cli('submission-limits', COMPETITION, '--json')
        if limits.returncode:
            return {'state': 'waiting_for_kaggle', 'reason': 'Cannot verify current allowance'}
        if json.loads(limits.stdout).get('numAllowedNow', 0) < 1:
            return {'state': 'waiting_for_allowance'}
        write_json(attempt, {'started_utc': datetime.now(timezone.utc).isoformat(),
            'message': description, 'csv_sha256': digest(csv_path)})
        response = cli('submit', COMPETITION, '-f', str(csv_path), '-m', description,
            '--wait', '300', '--poll-interval', '10')
        (folder / 'kaggle-submit.log').write_text(response.stdout + '\n' + response.stderr)
        previous = reconcile(listings(), description)
        if previous is None:
            return {'state': 'needs_attention', 'reason': 'Upload response unresolved; automatic duplicate prohibited'}
    status = str(previous.get('status', '')).upper()
    result = {'experiment': identifier, 'checked_utc': datetime.now(timezone.utc).isoformat(),
        'manifest_sha256': digest(path), 'submission': previous}
    write_json(folder / 'kaggle-result.json', result)
    if any(x in status for x in ('ERROR', 'FAIL')):
        return {'state': 'submission_failed', 'result': result}
    return {'state': 'complete' if 'COMPLETE' in status else 'scoring', 'result': result}


def main():
    d = directory()
    lock = (d / 'cpu-post.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data, states = load_subset(), {}
    while True:
        for identifier in config()['experiments']:
            if states.get(identifier, {}).get('state') in ('complete', 'needs_attention', 'submission_failed'):
                continue
            try:
                states[identifier] = process(identifier, data)
            except (RuntimeError, subprocess.TimeoutExpired):
                states[identifier] = {'state': 'waiting_for_kaggle'}
            except Exception as error:
                states[identifier] = {'state': 'needs_attention', 'reason': f'{type(error).__name__}: {error}'}
        write_json(d / 'cpu-post-state.json', {'pid': __import__('os').getpid(),
            'updated': time.time(), 'experiments': states})
        if all(x['state'] in ('complete', 'needs_attention', 'submission_failed') for x in states.values()):
            write_json(ROOT / 'outputs' / config()['campaign'] / 'kaggle-results.json', states)
            return
        queue = d / 'queue-state.json'
        if queue.exists():
            failed = {r['experiment'] for r in json.loads(queue.read_text()).get('failed', [])}
            for name in failed:
                if states[name]['state'] == 'waiting_for_verified_test':
                    states[name] = {'state': 'needs_attention', 'reason': 'GPU debug/train/export failed; evidence retained'}
        time.sleep(120)


if __name__ == '__main__':
    main()
