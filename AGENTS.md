# gaussian-hair Repository Rules

- `gaussian-hair` is a public, head-agnostic MIT 3DGS-to-strands groom reconstruction package.
- Keep it free of GNM-specific code, private character names, captures, and local machine paths.
- Consumes `gaussian-capture` `splat-bundle` inputs (or compatible manifests) plus any aligned head mesh; never imports `gaussian_head` or `workbench`.
- Maintain the `curvilinear_groom` compatibility alias package and keep all tests green before committing.
