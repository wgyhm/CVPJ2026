"""Seed-42 multilabel assignment with identical-pixel groups kept together."""

import random
from collections import Counter

SEED = 42


def make_split(labels, groups, seed=SEED):
    """Assign rare labels first; deficits use exact integer arithmetic."""
    generator = random.Random(seed)
    total = len(labels)
    remaining = [6858, 1715]
    assert sum(remaining) == total
    totals = Counter(label for image_id in sorted(labels) for label in sorted(labels[image_id]))
    deficits = [{label: count * capacity for label, count in totals.items()} for capacity in remaining]
    features = {
        key: Counter(label for image_id in members for label in sorted(labels[image_id]))
        for key, members in groups.items()
    }
    waiting = set(groups)
    with_label = {label: {key for key in groups if label in features[key]} for label in sorted(totals)}
    result = [set(), set()]

    def assign(key, priority):
        weight = len(groups[key])
        candidates = [fold for fold in (0, 1) if remaining[fold] >= weight]
        if not candidates:
            raise ValueError("Duplicate group cannot fit agreed split capacities")
        if priority is not None:
            best = max(deficits[fold][priority] for fold in candidates)
            candidates = [fold for fold in candidates if deficits[fold][priority] == best]
        capacity = max(remaining[fold] for fold in candidates)
        candidates = [fold for fold in candidates if remaining[fold] == capacity]
        chosen = generator.choice(candidates)
        result[chosen].update(groups[key])
        remaining[chosen] -= weight
        for label, count in features[key].items():
            deficits[chosen][label] -= count * total
            with_label[label].discard(key)
        waiting.remove(key)

    # Keep duplicate groups intact before allocating singleton images, which
    # then fill the exact remaining image capacities.
    duplicates = sorted(key for key in groups if len(groups[key]) > 1)
    generator.shuffle(duplicates)
    duplicates.sort(key=lambda key: -len(groups[key]))
    for key in duplicates:
        priority = min(features[key], key=lambda label: (totals[label], label))
        assign(key, priority)
    while waiting:
        counts = {
            label: sum(features[key][label] for key in keys)
            for label, keys in with_label.items()
            if keys
        }
        if not counts:
            for key in sorted(waiting):
                assign(key, None)
            break
        rare_count = min(counts.values())
        priority = generator.choice(
            sorted(label for label, count in counts.items() if count == rare_count)
        )
        selected = sorted(with_label[priority])
        generator.shuffle(selected)
        for key in selected:
            assign(key, priority)
    assert remaining == [0, 0]
    return result
