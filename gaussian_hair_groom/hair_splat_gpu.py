"""Local CUDA backend. Compiles only the installed, package-owned translation unit."""

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import torch


def _environment():
    env = os.environ.copy()
    if sys.platform != "win32" or shutil.which("cl"):
        return env
    installer = (
        Path(os.environ["ProgramFiles(x86)"])
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    vs = subprocess.check_output(
        [
            str(installer),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        text=True,
    ).strip()
    setup = Path(vs) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vs or not setup.exists():
        raise RuntimeError("Install the x64 Visual C++ build tools for nvcc")
    base = Path(env["SYSTEMROOT"])
    buildpath = os.pathsep.join(
        str(v)
        for v in [
            base / "System32",
            base,
            base / "System32" / "Wbem",
            base / "System32" / "WindowsPowerShell" / "v1.0",
        ]
    )
    variables = subprocess.check_output(
        'cmd.exe /d /c call "%CG_VS_SETUP%" >nul && set',
        env={**env, "CG_VS_SETUP": str(setup), "PATH": buildpath},
        text=True,
        errors="replace",
    )
    env.update(
        {
            k.upper(): v
            for k, _, v in (line.partition("=") for line in variables.splitlines())
            if k
        }
    )
    env["PATH"] += os.pathsep + os.environ["PATH"]
    return env


@lru_cache(maxsize=4)
def extension(arch):
    source = Path(__file__).with_name("tile.cu")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("The CUDA tile backend requires nvcc on PATH")
    version = subprocess.check_output([nvcc, "--version"])
    key = hashlib.sha256(
        source.read_bytes() + version + str(arch).encode()
    ).hexdigest()[:24]
    root = Path.home() / ".cache" / "torch" / "gaussian_hair_groom" / key
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = root / ("tile.dll" if sys.platform == "win32" else "tile.so")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            build = Path(tmp) / target.name
            cmd = [
                nvcc,
                "--shared",
                "-std=c++17",
                "-O3",
                f"-arch=sm_{int(arch)}",
                str(source),
                "-o",
                str(build),
            ]
            if sys.platform != "win32":
                cmd.extend(["-Xcompiler", "-fPIC"])
            else:
                cmd.extend(["-Xcompiler", "/Zc:preprocessor"])
            result = subprocess.run(
                check=False,
                args=cmd,
                cwd=tmp,
                env=_environment(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if result.returncode:
                raise RuntimeError("CUDA build failed\n" + result.stdout[-3000:])
            if not target.exists():
                build.replace(target)
    lib = ct.CDLL(str(target))
    for func, ints, ptrs in [
        (lib.count_bins, 4, 2),
        (lib.sort_bins, 5, 10),
        (lib.paint, 4, 13),
        (lib.fiber_shader, 1, 10),
    ]:
        func.argtypes = [ct.c_void_p] + [ct.c_int] * ints + [ct.c_void_p] * ptrs
        func.restype = ct.c_int
    lib.cast_errors.argtypes = (
        [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_float] + [ct.c_void_p] * 10
    )
    lib.cast_errors.restype = ct.c_int
    return lib


def _launch(lib, name, *args):
    ptr = [a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args]
    code = getattr(lib, name)(torch.cuda.current_stream().cuda_stream, *ptr)
    if code:
        raise RuntimeError(f"{name} failed with CUDA status {code}")


def _backend():
    a, b = torch.cuda.get_device_capability()
    return extension(10 * a + b)


class _Tiles(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, z, wall, h, w, beta, probe):
        with torch.cuda.device(data.device):
            lib = _backend()
            n = len(data)
            nx, ny = (w + 15) // 16, (h + 15) // 16

            def buf(shape, dtype=torch.int32):
                return torch.empty(shape, device=data.device, dtype=dtype)

            image = data.new_zeros((h, w, 6))
            moments = None
            if probe is not None:
                probe.segments = n
                moments = probe.moments = data.new_zeros((h, w, 3))
                moments[..., 2] = 1
            count = buf(n)
            _launch(lib, "count_bins", n, nx, ny, beta, data, count)
            prefix = count.cumsum(0, dtype=torch.int64)
            m = int(prefix[-1])
            ctx.empty = not m
            if not m:
                ctx.save_for_backward(data)
                return image
            if m > 100_000_000:
                raise ValueError("Tile allocation exceeds the index budget")
            span = buf((nx * ny, 2)).zero_()
            keys = buf((2, m), torch.int64)
            ids = buf(m)
            params = (
                n,
                m,
                nx,
                ny,
                beta,
                data,
                z,
                prefix.int(),
                keys[0],
                keys[1],
                buf(m),
                ids,
                span,
            )
            size = ct.c_size_t()
            _launch(lib, "sort_bins", *params, None, ct.byref(size))
            tmp = buf(size.value, torch.uint8)
            _launch(lib, "sort_bins", *params, tmp, ct.byref(size))
            del tmp, params, keys, prefix
            nb = nx * ny + (m + 63) // 64
            tasks = buf((nb, 2)).fill_(-1)
            cache = buf((nb, 256, 6), data.dtype) if ctx.needs_input_grad[0] else None
            _launch(
                lib,
                "paint",
                w,
                h,
                nb,
                beta,
                data,
                z,
                wall,
                ids,
                span,
                tasks,
                cache,
                image,
                None,
                None,
                moments,
                None,
                None,
            )
            ctx.save_for_backward(data, z, wall, ids, span, tasks, cache, image)
            ctx.beta, ctx.probe = beta, probe
            return image

    @staticmethod
    def backward(ctx, grad):
        if ctx.empty:
            return torch.zeros_like(ctx.saved_tensors[0]), *[None] * 6
        data, z, wall, ids, span, tasks, cache, image = ctx.saved_tensors
        h, w = image.shape[:2]
        with torch.cuda.device(data.device):
            result = torch.zeros_like(data)
            error = score = None
            if ctx.probe is not None:
                error = ctx.probe.error
                if error is not None:
                    error = error.to(data).contiguous()
                    if error.shape != (h, w):
                        raise ValueError("Expected one error per pixel")
                score = ctx.probe.score = data.new_zeros((len(data), 2))
            _launch(
                _backend(),
                "paint",
                w,
                h,
                len(tasks),
                ctx.beta,
                data,
                z,
                wall,
                ids,
                span,
                tasks,
                cache,
                image,
                grad.contiguous(),
                result,
                None,
                error,
                score,
            )
        return result, *[None] * 6


class _Cuticle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t, v, m, sh):
        out = torch.empty_like(t)
        ctx.save_for_backward(t, v, m, sh)
        _launch(
            _backend(),
            "fiber_shader",
            len(t),
            t,
            v,
            m,
            sh,
            out,
            None,
            None,
            None,
            None,
            None,
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        t, v, m, sh = ctx.saved_tensors
        dt, dv, dm = map(torch.empty_like, (t, v, m))
        dsh = sh.new_empty((len(t), 9, 3))
        _launch(
            _backend(),
            "fiber_shader",
            len(t),
            t,
            v,
            m,
            sh,
            None,
            grad.contiguous(),
            dm,
            dsh,
            dt,
            dv,
        )
        return dt, dv, dm, dsh.sum(dim=0)


def shade_fibers(t, v, m, sh):
    """Native differentiable front end of the tiled transmittance pass."""
    if (
        not t.is_cuda
        or not len(t)
        or t.shape != (len(t), 3)
        or v.shape != t.shape
        or m.shape != (len(t), 5)
        or sh.shape != (9, 3)
        or any(a.device != t.device or a.dtype != torch.float32 for a in (t, v, m, sh))
    ):
        raise ValueError("Invalid CUDA optical inputs")
    with torch.cuda.device(t.device):
        return _Cuticle.apply(*(a.contiguous() for a in (t, v, m, sh)))


def render_tiles(
    a, b, z, radius, mass, features, shape, wall, kernel, appearance=None, probe=None
):
    h, w = shape
    n = len(a)
    if not n or h <= 0 or w <= 0 or kernel not in ("gaussian", "beta"):
        raise ValueError("Expected positive extent and nonempty segments")
    if (
        features.shape not in ((n, 4), (n, 6))
        or a.shape != (n, 2)
        or b.shape != a.shape
    ):
        raise ValueError("Expected 2D endpoints and gray or RGB features")
    if any(t.shape != (n,) for t in (z, radius, mass)) or (
        wall is not None and wall.shape != (h, w)
    ):
        raise ValueError("Invalid depth, width, mass or visibility dimensions")
    if not a.is_cuda or any(
        t.device != a.device or t.dtype != torch.float32
        for t in (a, b, z, radius, mass, features, wall)
        if t is not None
    ):
        raise ValueError("Expected float32 inputs on one CUDA device")
    if appearance is not None:
        from .fiber_light import radiance

        rgb = radiance(appearance)
        if rgb.shape != (n, 3) or rgb.dtype != a.dtype or rgb.device != a.device:
            raise ValueError("Expected matching segment appearance")
        features = torch.cat((features[:, :1], rgb, features[:, -2:]), dim=1)
    gray = features.shape[1] == 4
    if gray:
        features = torch.nn.functional.pad(features, (0, 2))
    data = torch.cat([a, b, radius[:, None], mass[:, None], features], 1).contiguous()
    out = _Tiles.apply(
        data,
        z.detach().contiguous(),
        None if wall is None else wall.detach().contiguous(),
        h,
        w,
        int(kernel == "beta"),
        probe,
    )
    return out[:, :, :4] if gray else out
