"""Intrinsic station attributes shared with the NumPy-only DCC reader."""

import numpy as np

ETA = 1.55
EU = (0.419, 0.697, 1.37)
PHEO = (0.187, 0.400, 1.05)
ATTRIBUTES = ("eumelanin", "pheomelanin", "roughness")


def has_optics(archive):
    keys = [k in archive for k in ATTRIBUTES]
    if any(keys) and not all(keys):
        raise ValueError("Incomplete optical material")
    return all(keys)


def station_attributes(archive):
    """Read all three physical layers or none. Never infer a missing channel."""
    if has_optics(archive):
        n = len(archive["offsets"]) - 1
        sizes = np.diff(archive["offsets"].astype(np.int64))
        if n <= 0 or sizes[0] < 2 or not np.all(sizes == sizes[0]):
            raise ValueError("Expected regular station grids")
        for k in ATTRIBUTES:
            v = archive[k]
            lo, hi = (0.01, 1.0) if k == "roughness" else (0.0, 64.0)
            if (
                v.dtype.kind != "f"
                or v.shape != (n, sizes[0])
                or not np.all((lo <= v) & (v <= hi))
            ):
                raise ValueError(f"Invalid station field {k}")
            yield k, v.astype("f4", copy=False).ravel()


def absorption_basis(archive):
    """One broadband extinction calibration per material, repeated per fiber."""
    if "absorbers" not in archive:
        return np.asarray([EU, PHEO], dtype="f")
    v = archive["absorbers"]
    if (
        v.shape != (len(archive["offsets"]) - 1, 2, 3)
        or not len(v)
        or v.dtype.kind != "f"
        or not np.all((v > 0) & (v < 8))
        or not np.all(v == v[0])
    ):
        raise ValueError("Invalid broadband absorption basis")
    return v[0]
