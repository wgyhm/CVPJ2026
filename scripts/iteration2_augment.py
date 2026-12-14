"""Shared worker-visible Mosaic schedule with per-epoch audit counters."""
import os


def probability(epoch, gradual, close):
    if not 1 <= epoch <= 300:
        raise ValueError('Epoch must be in 1..300')
    if close and epoch >= 271:
        return 0.0
    return .2 * min(1., max(0., (epoch - 30) / 30)) if gradual else .2


class SharedMosaic:
    """Set p inside each worker immediately before applying the real transform."""
    def __init__(self, transform, control, audit):
        self.transform, self.control, self.audit = transform, control, audit

    def __call__(self, labels):
        with self.control.get_lock():
            epoch, p = self.control[:]
        self.transform.p = p
        row = int(epoch) * 4
        with self.audit.get_lock():
            self.audit[row] += 1
            self.audit[row+1] += p
            self.audit[row+2] = p
            self.audit[row+3] = os.getpid()
        return self.transform(labels)


def install(transform, control, audit, seen=None):
    seen = set() if seen is None else seen
    if id(transform) in seen:
        return 0
    seen.add(id(transform))
    count = 0
    children = getattr(transform, 'transforms', [])
    for index, child in enumerate(children):
        if type(child).__name__ == 'Mosaic':
            children[index] = SharedMosaic(child, control, audit)
            count += 1
        else:
            count += install(child, control, audit, seen)
    child = getattr(transform, 'pre_transform', None)
    if child is not None:
        count += install(child, control, audit, seen)
    return count
