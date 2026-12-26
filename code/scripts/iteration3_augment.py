"""Disable optional photometric extras and describe the effective transform graph."""


def clean_transforms(transform, seen=None):
    seen = set() if seen is None else seen
    if id(transform) in seen:
        return
    seen.add(id(transform))
    children = getattr(transform, "transforms", None)
    if isinstance(children, list):
        children[:] = [x for x in children if type(x).__name__ != "Albumentations"]
        for child in children:
            clean_transforms(child, seen)
    child = getattr(transform, "pre_transform", None)
    if child is not None:
        clean_transforms(child, seen)


def transform_inventory(transform, seen=None):
    seen = set() if seen is None else seen
    if id(transform) in seen:
        return []
    seen.add(id(transform))
    attrs = (
        "p",
        "hgain",
        "sgain",
        "vgain",
        "direction",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
    )
    result = [
        {
            "type": type(transform).__name__,
            **{k: getattr(transform, k) for k in attrs if hasattr(transform, k)},
        }
    ]
    for child in getattr(transform, "transforms", []):
        result.extend(transform_inventory(child, seen))
    child = getattr(transform, "pre_transform", None)
    if child is not None:
        result.extend(transform_inventory(child, seen))
    return result
