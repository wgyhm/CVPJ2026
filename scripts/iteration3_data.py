"""Immutable, grouped multilabel 30% train and full val inside the original split boundaries."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
from pathlib import Path

from amia_data import Dataset, ROOT, SPLITS, rows, check_images, prepare
from amia_checkpoint import write_json

CONFIG = ROOT / 'configs/yolo26-iteration3.json'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def select_groups(labels, groups, capacity, seed):
    """Two-way iterative multilabel assignment, with exact image capacities."""
    rng = random.Random(seed)
    remaining = [capacity, len(labels) - capacity]
    total = len(labels)
    totals = Counter(x for v in labels.values() for x in v)
    deficits = [{c: n * size for c, n in totals.items()} for size in remaining]
    features = {g: Counter(c for i in ids for c in labels[i]) for g, ids in groups.items()}
    waiting = set(groups)
    by_label = {c: {g for g, values in features.items() if c in values} for c in totals}
    result = [set(), set()]
    def assign(g, label):
        weight = len(groups[g])
        eligible = [k for k in (0, 1) if remaining[k] >= weight]
        if not eligible:
            raise ValueError('Duplicate group cannot fit subset capacities')
        if label is not None:
            best = max(deficits[k][label] for k in eligible)
            eligible = [k for k in eligible if deficits[k][label] == best]
        best_capacity = max(remaining[k] for k in eligible)
        chosen = rng.choice([k for k in eligible if remaining[k] == best_capacity])
        result[chosen].update(groups[g])
        remaining[chosen] -= weight
        for c, n in features[g].items():
            deficits[chosen][c] -= n * total
            by_label[c].discard(g)
        waiting.remove(g)
    duplicates = sorted(g for g in groups if len(groups[g]) > 1)
    rng.shuffle(duplicates)
    duplicates.sort(key=lambda g: -len(groups[g]))
    for g in duplicates:
        assign(g, min(features[g], key=lambda c: (totals[c], c)))
    while waiting:
        counts = {c: sum(features[g][c] for g in gs) for c, gs in by_label.items() if gs}
        rare = min(counts.values())
        c = rng.choice(sorted(c for c in counts if counts[c] == rare))
        chosen_groups = sorted(by_label[c])
        rng.shuffle(chosen_groups)
        for g in chosen_groups:
            assign(g, c)
    assert remaining == [0, 0]
    return sorted(result[0])


def feature_labels(data, ids):
    result = {}
    for i in ids:
        labels = {c for c, _ in data.boxes[i]} or {14}
        w, h = data.sizes[i]
        if any(min((b[2]-b[0])*1024/w, (b[3]-b[1])*1024/h) < 16 for _, b in data.boxes[i]):
            labels.add(15)
        result[i] = labels
    return result


def subset_path():
    cfg = json.loads(CONFIG.read_text())
    return ROOT / 'experiments' / cfg['campaign'] / 'subset.json'


def load_subset():
    data = Dataset.load()
    record = json.loads(subset_path().read_text())
    for s in ('train', 'val'):
        if digest(SPLITS / f'{s}_ids.csv') != record['source_sha256'][s]:
            raise ValueError('Original split changed')
        ids = record['ids'][s]
        if not set(ids) <= set(data.ids[s]):
            raise ValueError('Subset crossed original split boundary')
        if s == 'val' and ids != data.ids[s]:
            raise ValueError('Validation must preserve the entire original ordered split')
        data.ids[s] = ids
    return data


def main():
    config = json.loads(CONFIG.read_text())
    target = subset_path()
    if target.exists():
        raise FileExistsError('Keep the existing immutable subset')
    data = Dataset.load()
    pixels = {Path(r['remote_name']).stem: r['pixel_sha256'] for r in rows(ROOT / 'data/manifests/amia-validated-files.csv') if r['remote_name'].endswith('.png')}
    record = {'algorithm':'capacity-constrained-iterative-multilabel-grouped-v1', 'seed':config['subset']['seed'],
              'source_sha256':{s:digest(SPLITS/f'{s}_ids.csv') for s in ('train','val')},
              'ids':{}, 'statistics':{}, 'patient_id':'No patient identifier in the official image/annotation metadata; pixel duplicates grouped.'}
    selected_hashes = {}
    for s in ('train','val'):
        labels = feature_labels(data, data.ids[s])
        groups = defaultdict(list)
        for i in data.ids[s]:
            groups[pixels[i]].append(i)
        ids = list(data.ids[s]) if s == 'val' else select_groups(labels, groups, config['subset'][s], config['subset']['seed'])
        counts = Counter(c for i in ids for c in labels[i])
        if any(counts[c] == 0 for c in range(15)):
            raise ValueError('Subset misses an abnormal class or normal images')
        check_images(s, ids)
        record['ids'][s] = ids
        record['statistics'][s] = {'images':len(ids), 'class_images':dict(counts), 'boxes':sum(len(data.boxes[i]) for i in ids), 'class_boxes':dict(Counter(c for i in ids for c,b in data.boxes[i])), 'source_class_images':dict(Counter(c for i in data.ids[s] for c in labels[i]))}
        selected_hashes[s] = {pixels[i] for i in ids}
    assert not selected_hashes['train'] & selected_hashes['val']
    assert not set(record['ids']['train']) & set(record['ids']['val'])
    write_json(target, record)
    data = load_subset()
    prepared = prepare(data, ROOT / 'models/yolo26/prepared' / config['campaign'] / 'formal')
    write_json(target.parent/'data-ready.json', {'subset_sha256':digest(target), 'config_sha256':digest(CONFIG), 'prepared':str(prepared), 'statistics':record['statistics']})
    print(json.dumps({'prepared':str(prepared),'statistics':record['statistics']}, ensure_ascii=False))

if __name__ == '__main__':
    main()
