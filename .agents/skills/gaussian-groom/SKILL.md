---
name: gaussian-groom
description: Use for multiview strand evidence, rod fitting, root transfer or groom export when adding detail could disrupt established strand families, silhouettes or skin clearance.
---

# Gaussian Groom

Identify the exact scalp mesh, units, calibrated bundle, view split, fibre ordering and approved groom. Compare a full turn including the rear and both temples, then look at individual roots and tips. Keep scalp, brow, lash and background evidence distinct.

## Isolate the source of the loss

- Inspect [the pipeline](../../../docs/PIPELINE.md), [rod stages](../../../docs/RODS.md) and [the actual dispatch](../../../gaussian_hair_groom/pipeline.py). Check which branch consumed the fields in the loaded job. Follow measured visibility, uncertainty and strand support to decoded output. Document substitutions for the research mechanism being tried.
- For missing dark strands inspect [dark ridge recovery](../../../gaussian_hair_groom/dark_ridges.py) and the `recover_dark_strands` option. Compare with the same primary seeds, spatial extent, recipe and budget. A dark pixel alone gives no direction or attachment. Check both sides of a ridge, continuation to an existing lock, distinct view support and exclusion by bare skin. Compare family identities before and after reduction. Total count can hide reshuffling.
- When host geometry changes, verify the original triangles, barycentric roots, guide motion, length, taper and radii. Recheck clearance along moving segments after decoding. Inspect silhouette, density and exposed skin at delivery resolution and in novel angles. Keep a no-recovery comparison.

## Reproduce the risky cases

With the rod and test extras installed, run from the checkout root

```sh
python -m pytest -q tests/test_dark_ridges.py tests/test_rod_routes.py tests/test_rods.py tests/test_error_volume.py tests/test_bundle_and_compat.py
```

Exercise the full suite before committing. When a new evidence path wins, retain a synthetic reproduction of the previous loss and update the relevant stage link here. Keep private captures external.
