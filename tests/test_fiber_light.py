import numpy as np
import pytest
import torch
from torch.autograd import gradcheck

from gaussian_hair_groom.fiber_light import (
    FiberLight,
    absorption,
    light_basis,
    lobes,
    path_amplitudes,
    radiance,
)
from gaussian_hair_groom.hair_splat import rasterize
from gaussian_hair_groom.pigment import EU, PHEO


def inputs():
    t = torch.tensor([[0.14, 0.76, 0.3], [0.3, 0.4, -0.8]], dtype=torch.double)
    v = t.new_tensor([[0.2, 0.4, 0.7], [-0.2, -0.3, 0.21]])
    sh = t.new_tensor(np.random.default_rng(83).normal(-0.06, 0.36, (9, 3)))
    m = t.new_tensor([[0.58, 0.14, 0.31, 1.4], [2, 0.27, 0.22, 2.6]])
    return tuple(x.requires_grad_() for x in (t, v, m, sh, t.new_tensor([EU, PHEO])))


def test_complete_lobe_derivative():
    assert gradcheck(
        lambda *args: radiance(FiberLight(*args)), inputs(), fast_mode=False
    )


def test_optical_tiles_tensor_reference_derivative():
    def run(*args):
        x = args[0]
        a = x.new_tensor([[2.0, 1.4], [0.5, 0.8]])
        b = x.new_tensor([[5.0, 5.0], [5.5, 3.0]])
        z = x.new_tensor([4.0, 4.1])
        k = x.new_tensor([[19.0, 0.0, 3.0], [0, 19.0, 3.0], [0, 0, 1]])
        return rasterize(
            (a, b),
            (z, z),
            None,
            z / 5,
            k,
            (6, 7),
            z * 0.035,
            z * 0.6,
            None,
            "beta",
            depth_mode="midpoint",
            appearance=FiberLight(*args),
        )[1:4, 2:5, 1:4]

    assert gradcheck(run, inputs(), fast_mode=True)


def test_optical_channels_do_not_change_area_or_orientation():
    x = inputs()[0]
    a = x.new_tensor([[2.0, 1.4], [0.5, 0.8]])
    b = x.new_tensor([[5.0, 5.0], [5.5, 3.0]])
    z = x.new_tensor([4.0, 4.1])

    def run(op):
        return rasterize(
            (a, b),
            (z, z),
            None,
            z / 5,
            torch.eye(3),
            (6, 7),
            z * 0.16,
            z * 0.6,
            torch.zeros_like(z),
            depth_mode="midpoint",
            appearance=op,
        )

    old, new = run(None), run(FiberLight(*inputs()))
    torch.testing.assert_close(old[..., [0, 2, 3]], new[..., [0, 4, 5]])
    assert new[..., 1:4].max() > 0


def test_black_pigment_does_not_change_reflection():
    t, v, m, sh, basis = inputs()
    a = FiberLight(t, v, m, sh, basis).normalized()
    bright = lobes(*a)
    dark = lobes(a[0], a[1], m + m.new_tensor([3, 2, 0, 0]), sh)
    torch.testing.assert_close(bright[:, 0], dark[:, 0], rtol=0, atol=0)
    assert torch.all(bright[:, 1:] > dark[:, 1:])
    assert (bright > 0).all()
    torch.testing.assert_close(bright.sum(1), radiance(FiberLight(t, v, m, sh)))


def test_probe_rotation_moves_glints_and_preserves_isotropic_environment():
    t, v, m, _, _ = inputs()
    t = t.new_tensor([[0, 1.0, 0], [0, 1.0, 0]])
    v = t.new_tensor([[1.0, 0, 0], [0, 0, 1.0]])
    m = m[:1].expand(2, -1)
    sh = t.new_zeros(9, 3)

    def emit():
        return radiance(FiberLight(t, v, m, sh))

    neutral = emit()
    torch.testing.assert_close(neutral[0], neutral[1])
    sh[1] = 1
    a = emit()
    sh[1] = 0
    sh[3] = 1
    b = emit()
    assert not torch.allclose(a, b)
    torch.testing.assert_close(a, b.flip(0))


def test_roughness_blurs_higher_harmonics_and_parallel_rays_stay_finite():
    t, v, m, sh, _ = inputs()
    y = light_basis(v, m[:, 2])
    z = light_basis(v, m[:, 2] + 0.2)
    assert torch.all(z[:, 1:].abs() < y[:, 1:].abs())
    x = radiance(FiberLight(t, t, m, sh))
    assert torch.isfinite(x).all()
    x.sum().backward()
    assert torch.isfinite(t.grad).all()


def test_two_stream_return_and_evanescent_transmission():
    a = torch.tensor([[0.25]])
    sigma = absorption(a[:, 0], a[:, 0])
    p = path_amplitudes(a, sigma, a * 0)
    deep = path_amplitudes(a, sigma, a * 12)
    assert (p[-1] == 0).all() and (deep[-1] > 0).all()
    assert all((x > y).all() for x, y in zip(p[:3], deep[:3], strict=True))
    with pytest.raises(ValueError):
        radiance(FiberLight(a, a, a, a))
