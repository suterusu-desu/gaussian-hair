# Notices

The MIT copyright notice in LICENSE covers the original strand code and is retained here. New code is distributed under the same MIT terms. The synthetic demonstration is generated procedurally. No external models, images, trained weights or binary libraries are bundled.

- The continuous segment renderer is an independent implementation following Shramko et al., [Spaghetti Splatting](https://arxiv.org/abs/2611.12716v2). No reference renderer source is included.
- The error volume is an independent implementation from the published equations of Hahlbohm et al., [EViL](https://arxiv.org/abs/2612.39566). No source of its authors is included.
- [gsplat 1.5.3](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3) is used through its Python projection and rasterization APIs under [Apache-2.0](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/LICENSE).
- The optional native renderer requires a separately installed NVIDIA CUDA Toolkit, including its CUB device radix sort API, and a compatible host compiler. The package ships its own CUDA source. It contains no toolkit headers or precompiled device code.
- The opacity controls and effective-rank objective are independent implementations inspired by Wispy to Voluminous and GroomCap. No datasets or checkpoints are required by the code.
- [Google GNM](https://github.com/google/GNM) is optional. Users provide any head geometry and are responsible for its terms.
- NumPy, SciPy, Numba, PyTorch, OpenCV, embreex, trimesh, Pillow, pytest, the optional MCP Python SDK and their dependencies are separately installed. Consult each distribution for its notices and platform-specific components.
- Blender is launched separately for authoring, rendering and exchange. Its Python module is used inside its own process. No copy of the application or its libraries is distributed here.

The repository license covers the source supplied here. It grants no rights to external data, likenesses or third-party tools.
