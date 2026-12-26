# gaussian-hair-groom Repository Rules

- `gaussian-hair-groom` is a public, head-agnostic MIT 3DGS-to-strands groom reconstruction package.
- Keep it free of GNM-specific code, private character names, captures, and local machine paths.
- Consumes `gaussian-capture` `splat-bundle` inputs (or compatible manifests) plus any aligned head mesh; never imports `gaussian_gnm_fit`, `gaussian_head_actor`, `gaussian_head`, or `workbench`.
- Maintain the `gaussian_hair` and `curvilinear_groom` compatibility alias packages and keep all tests green before committing.
