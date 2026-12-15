import pytest
import drjit as dr
import mitsuba as mi

from mitsuba.scalar_rgb.test.util import fresolver_append_path


@fresolver_append_path
@pytest.mark.parametrize('filter_type', ['nearest', 'bilinear'])
@pytest.mark.parametrize('wrap_mode', ['repeat', 'clamp', 'mirror'])
def test01_sample_position(variants_vec_backends_once, filter_type, wrap_mode):
    bitmap = mi.load_dict({
        "type" : "bitmap",
        "filename" : "resources/data/common/textures/carrot.png",
        "filter_type" : filter_type,
        "wrap_mode" : wrap_mode
    })

    chi2 = mi.chi2.ChiSquareTest(
        domain=mi.chi2.PlanarDomain(mi.ScalarBoundingBox2f([0, 0], [1, 1])),
        sample_func=lambda s: bitmap.sample_position(s)[0],
        pdf_func=lambda p: bitmap.pdf_position(p),
        sample_dim=2,
        res=201,
        ires=8
    )

    assert chi2.run()


@fresolver_append_path
def test02_eval_grad(variant_scalar_rgb, np_rng):
    # Tests evaluating the texture gradient under different rotation
    delta = 1e-4
    si = mi.SurfaceInteraction3f()
    for u01 in np_rng.random((10, 1)):
        angle = 360.0*u01[0]
        bitmap = mi.load_dict({
            "type" : "bitmap",
            "filename" : "resources/data/common/textures/noise_8x8.png",
            "to_uv" : mi.ScalarTransform4f().rotate([0, 0, 1], angle)
        })
        for uv in np_rng.random((10, 2)):
            si.uv = mi.Vector2f(uv)
            f = bitmap.eval_1(si)
            si.uv = uv + mi.Vector2f(delta, 0)
            fu = bitmap.eval_1(si)
            si.uv = uv + mi.Vector2f(0, delta)
            fv = bitmap.eval_1(si)
            gradient_finite_difference = mi.Vector2f((fu - f)/delta, (fv - f)/delta)
            si.uv = mi.Vector2f(uv)
            gradient_analytic = bitmap.eval_1_grad(si)
            scale = dr.maximum(mi.Vector2f(1.0), dr.abs(gradient_analytic))
            assert dr.all(dr.abs(gradient_finite_difference - gradient_analytic) / scale < 5e-2)


@fresolver_append_path
@pytest.mark.parametrize('wrap_mode', ['repeat', 'clamp', 'mirror'])
def test03_wrap(variants_vec_backends_once_rgb, wrap_mode):
    bitmap = mi.load_dict({
        "type"      : "bitmap",
        "filename"  : "resources/data/common/textures/noise_8x8.png",
        "wrap_mode" : wrap_mode,
        "format"    : "variant"
    })

    def eval_ranges(range_x, range_y):
        xv, yv = dr.meshgrid(range_x, range_y)

        si = dr.zeros(mi.SurfaceInteraction3f)
        si.uv = [xv, yv]

        return bitmap.eval_3(si)

    axis_res = 20

    x = dr.linspace(mi.Float, 0, 1, axis_res)
    y = dr.linspace(mi.Float, 0, 1, axis_res)
    ref = eval_ranges(x, y)

    if wrap_mode == 'repeat':
        # Top left
        x = dr.linspace(mi.Float, -1, 0, axis_res)
        y = dr.linspace(mi.Float, -1, 0, axis_res)
        assert dr.allclose(0, ref - eval_ranges(x, y), atol=1e-04)

        # Bottom right
        x = dr.linspace(mi.Float, 1, 2, axis_res)
        y = dr.linspace(mi.Float, 1, 2, axis_res)
        assert dr.allclose(0, ref - eval_ranges(x, y), atol=1e-04)

    elif wrap_mode == 'clamp':
        # Top
        x           = dr.linspace(mi.Float, 0, 1, axis_res)
        y           = dr.linspace(mi.Float, -1, 0, axis_res)
        y_expected  = dr.linspace(mi.Float, 0, 0, axis_res)
        assert dr.allclose(eval_ranges(x, y_expected), eval_ranges(x,y),
            atol=1e-04)

        # Bottom
        x           = dr.linspace(mi.Float, 0, 1, axis_res)
        y           = dr.linspace(mi.Float, 1, 2, axis_res)
        y_expected  = dr.linspace(mi.Float, 1, 1, axis_res)
        assert dr.allclose(eval_ranges(x, y_expected), eval_ranges(x,y),
            atol=1e-04)

        # Left
        x           = dr.linspace(mi.Float, -1, 0, axis_res)
        y           = dr.linspace(mi.Float, 0, 1, axis_res)
        x_expected  = dr.linspace(mi.Float, 0, 0, axis_res)
        assert dr.allclose(eval_ranges(x_expected, y), eval_ranges(x,y),
            atol=1e-04)

        # Right
        x           = dr.linspace(mi.Float, 1, 2, axis_res)
        y           = dr.linspace(mi.Float, 0, 1, axis_res)
        x_expected  = dr.linspace(mi.Float, 1, 1, axis_res)
        assert dr.allclose(eval_ranges(x_expected, y), eval_ranges(x,y),
            atol=1e-04)

    elif wrap_mode == 'mirror':
        # Top left
        x = dr.linspace(mi.Float, 0, -1, axis_res)
        y = dr.linspace(mi.Float, 0, -1, axis_res)
        assert dr.allclose(0, ref - eval_ranges(x, y), atol=1e-04)

        # Bottom right
        x = dr.linspace(mi.Float, 2, 1, axis_res)
        y = dr.linspace(mi.Float, 2, 1, axis_res)
        assert dr.allclose(0, ref - eval_ranges(x, y), atol=1e-04)


@fresolver_append_path
def test04_eval_rgb(variants_vec_backends_once_rgb):
    # RGB image
    bitmap = mi.load_dict({
        'type' : 'bitmap',
        'filename' : 'resources/data/common/textures/carrot.png'
    })

    x_res, y_res =  bitmap.resolution()
    # Coordinates of green pixel: (7, 1)
    x = (1 / x_res) * 7 + (1 / (2 * x_res))
    y = (1 / y_res) * 1 + (1 / (2 * y_res))

    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [x, y]

    mono = bitmap.eval_1(si)
    color = bitmap.eval_3(si)
    spec = bitmap.eval(si)

    expected = [0.0012, 0.1946, 0.0241]
    assert dr.allclose(0, color - spec)
    assert dr.allclose(expected, color, atol=1e-04)
    assert dr.allclose(mi.luminance(expected), mono, atol=1e-04)

    # Grayscale image
    bitmap = mi.load_dict({
        'type' : 'bitmap',
        'filename' : 'resources/data/common/textures/noise_02.png',
        'format' : 'variant'
    })

    x_res, y_res = bitmap.resolution()
    # Coordinates of gray pixel: (0, 15)
    x = (1 / x_res) * 0 + (1 / (2 * x_res))
    y = (1 / y_res) * 15 + (1 / (2 * y_res))

    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [x, y]

    mono = bitmap.eval_1(si)
    # HSR (a89facc4): eval_3() on a 1-channel bitmap broadcasts instead of
    # throwing, matching eval() and Cycles' make_float4(f, f, f, 1).
    color = bitmap.eval_3(si)
    assert dr.allclose(color, mi.Color3f(mono))
    spec = bitmap.eval(si)

    expected = 0.5395
    assert dr.allclose(expected, spec, atol=1e-04)
    assert dr.allclose(expected, mono, atol=1e-04)

@fresolver_append_path
def test05_eval_spectral(variants_vec_backends_once_spectral):
    import numpy as np

    # RGB image
    bitmap = mi.load_dict({
        'type' : 'bitmap',
        'filename' : 'resources/data/common/textures/carrot.png'
    })

    x_res, y_res =  bitmap.resolution()
    # Coordinates of green pixel: (7, 1)
    x = (1 / x_res) * 7 + (1 / (2 * x_res))
    y = (1 / y_res) * 1 + (1 / (2 * y_res))

    si = dr.zeros(mi.SurfaceInteraction3f)
    si.wavelengths = np.linspace(mi.MI_CIE_MIN, mi.MI_CIE_MAX, mi.MI_WAVELENGTH_SAMPLES)
    si.uv = [x, y]

    spec = bitmap.eval(si)
    expected = [0.0023, 0.1910, 0.0059, 0.0003]
    assert dr.allclose(expected, spec, atol=1e-04)

    # The sRGB data remains available alongside the upsampled spectrum
    color = bitmap.eval_3(si)
    assert dr.allclose([0.0012, 0.1946, 0.0242], color, atol=1e-04)
    assert dr.allclose(mi.luminance(color), bitmap.eval_1(si), atol=1e-04)

    # Grayscale image
    bitmap = mi.load_dict({
        'type' : 'bitmap',
        'filename' : 'resources/data/common/textures/noise_02.png'
    })

    x_res, y_res =  bitmap.resolution()
    # Coordinates of gray pixel: (0, 15)
    x = (1 / x_res) * 0 + (1 / (2 * x_res))
    y = (1 / y_res) * 15 + (1 / (2 * y_res))

    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [x, y]

    mono = bitmap.eval_1(si)
    # HSR (a89facc4): eval_3() on a 1-channel bitmap broadcasts instead of
    # throwing, matching eval() and Cycles' make_float4(f, f, f, 1).
    color = bitmap.eval_3(si)
    assert dr.allclose(color, mi.Color3f(mono))
    spec = bitmap.eval(si)

    expected = 0.5394
    assert dr.allclose(expected, spec, atol=1e-04)
    assert dr.allclose(expected, mono, atol=1e-04)


def test06_tensor_load(variants_all_rgb):
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [0.3, 0.7]

    bitmap = mi.load_dict({
        'type' : 'bitmap',
        'data' : dr.ones(mi.TensorXf, shape = [30, 30, 3]),
        'raw' : True
    })

    assert dr.allclose(bitmap.eval(si), 1.0)
    assert dr.allclose(bitmap.mean(), 1.0)
    assert dr.allclose(bitmap.max(), 1.0)

    bitmap = mi.load_dict({
        'type' : 'bitmap',
        'data' : dr.full(mi.TensorXf, 3.0, shape = [30, 30, 3]),
        'raw' : True
    })

    assert dr.allclose(bitmap.eval(si), 3.0)
    assert dr.allclose(bitmap.mean(), 3.0)
    assert dr.allclose(bitmap.max(), 3.0)

    bitmap = mi.load_dict({
        'type' : 'bitmap',
        'data' : mi.TensorXf([3.0, 0.0, 0.0] * 4, shape = (2, 2, 3)),
        'raw' : True
    })

    assert dr.allclose(bitmap.max(), 3.0)


@fresolver_append_path
@pytest.mark.parametrize('filter_type', ['nearest', 'bilinear'])
@pytest.mark.parametrize('wrap_mode', ['repeat', 'clamp', 'mirror'])
def test07_sample_position_consistency(variants_vec_backends_once, filter_type, wrap_mode):
    bitmap = mi.load_dict({
        "type" : "bitmap",
        "filename" : "resources/data/common/textures/carrot.png",
        "filter_type" : filter_type,
        "wrap_mode" : wrap_mode
    })

    N = 10000
    x = dr.linspace(mi.Float, 0, 1, N)
    x, y = dr.meshgrid(x, x)
    out = bitmap.sample_position(mi.Point2f(x, y))
    pdf = bitmap.pdf_position(mi.Point2f(out[0]))

    assert dr.allclose(out[1], pdf)


@fresolver_append_path
def test08_to_uv(variant_scalar_rgb):
    transform = mi.ScalarTransform3f().translate([2,4]).scale([3, 9]).rotate(45)

    bitmap = mi.load_dict({
        "type" : "bitmap",
        "filename" : "resources/data/common/textures/noise_8x8.png",
        "to_uv" : transform
    })

    params = mi.traverse(bitmap)
    assert params["to_uv"] == transform


@fresolver_append_path
def test09_eval_u8(variants_vec_backends_once_rgb):
    # 8-bit sRGB storage decodes on lookup; it should agree with the float path
    # (which decodes the same 8-bit source at load time) to within 8-bit /
    # hardware-sRGB tolerance, for evaluation and the importance-sampling mean.
    common = {
        'type'     : 'bitmap',
        'filename' : 'resources/data/common/textures/carrot.png'
    }
    tex_ref = mi.load_dict({ **common, 'format' : 'variant' })
    tex_u8  = mi.load_dict({ **common, 'format' : 'uint8' })

    x_res, y_res = tex_ref.resolution()
    # Coordinates of green pixel: (7, 1)
    x = (1 / x_res) * 7 + (1 / (2 * x_res))
    y = (1 / y_res) * 1 + (1 / (2 * y_res))

    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [x, y]

    assert dr.allclose(tex_ref.eval_3(si), tex_u8.eval_3(si), atol=2e-3)
    assert dr.allclose(tex_ref.eval_1(si), tex_u8.eval_1(si), atol=2e-3)
    assert dr.allclose(tex_ref.mean(), tex_u8.mean(), atol=2e-3)
    assert dr.allclose(tex_ref.max(), tex_u8.max(), atol=2e-3)


@fresolver_append_path
def test10_eval_u8_spectral(variants_vec_backends_once_spectral):
    # The upsampling coefficients derived from 8-bit sRGB storage should match
    # those of the float path
    common = {
        'type'     : 'bitmap',
        'filename' : 'resources/data/common/textures/carrot.png'
    }
    tex_ref = mi.load_dict({ **common, 'format' : 'variant' })
    tex_u8  = mi.load_dict({ **common, 'format' : 'uint8' })

    x_res, y_res = tex_ref.resolution()
    x = (1 / x_res) * 7 + (1 / (2 * x_res))
    y = (1 / y_res) * 1 + (1 / (2 * y_res))

    si = dr.zeros(mi.SurfaceInteraction3f)
    samples = [450., 550., 600., 650.]
    si.wavelengths = [mi.Float(samples)] if mi.MI_WAVELENGTH_SAMPLES == 1 else samples
    si.uv = [x, y]

    assert dr.allclose(tex_ref.eval(si), tex_u8.eval(si), atol=2e-3)
    assert dr.allclose(tex_ref.eval_3(si), tex_u8.eval_3(si), atol=2e-3)


def test11_u8_small_bitmap_upsample(variants_vec_backends_once_rgb, tmpdir):
    # A 1x1 uint8 bitmap must be padded to 2x2 for bilinear filtering.
    import numpy as np
    import os

    bmp = mi.Bitmap(np.array([[[200, 100, 50]]], dtype=np.uint8))
    bmp.set_srgb_gamma(True)

    tmp_file = os.path.join(str(tmpdir), 'out.png')
    bmp.write(tmp_file)

    tex = mi.load_dict({
        'type'     : 'bitmap',
        'filename' : tmp_file,
        'format'   : 'uint8',
    })

    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [0.5, 0.5]
    val = tex.eval_3(si)
    assert dr.all(val > 0)


@pytest.mark.parametrize('channels', [1, 3])
def test12_eval_grad_anisotropic(variant_scalar_rgb, channels):
    """The gradient follows the ``to_uv`` transform, including when a
    non-square resolution scales the two axes differently."""
    import numpy as np
    h, w = 16, 64
    r, c = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    plane = 0.3 * c / (w - 1) + 0.7 * r / (h - 1)
    values = np.float32(plane if channels == 1 else
                        np.stack([plane, 0.5 * plane[:, ::-1], 0.25 + 0.2 * plane], -1))

    # Keep the unit square fixed so that the probes below stay clear of the
    # clamped border, where the gradient vanishes and the test says nothing
    def centered(t):
        return (mi.ScalarTransform4f().translate([0.5, 0.5, 0]) @ t @
                mi.ScalarTransform4f().translate([-0.5, -0.5, 0]))

    delta = 1e-3
    for transform in [mi.ScalarTransform4f(),
                      centered(mi.ScalarTransform4f().scale([2, 1.8, 1])),
                      centered(mi.ScalarTransform4f().rotate([0, 0, 1], 30)),
                      centered(mi.ScalarTransform4f().rotate([0, 0, 1], -50)
                               .scale([2, 1, 1]))]:
        tex = mi.load_dict({'type': 'bitmap', 'raw': True, 'to_uv': transform,
                            'wrap_mode': 'clamp', 'bitmap': mi.Bitmap(values)})
        si = mi.SurfaceInteraction3f()

        for uv in [(0.37, 0.51), (0.62, 0.28), (0.45, 0.45)]:
            def eval_at(du, dv):
                si.uv = mi.Point2f(uv[0] + du, uv[1] + dv)
                return tex.eval_1(si)

            fd = mi.Vector2f((eval_at(delta, 0) - eval_at(-delta, 0)) / (2 * delta),
                             (eval_at(0, delta) - eval_at(0, -delta)) / (2 * delta))
            si.uv = mi.Point2f(*uv)
            grad = tex.eval_1_grad(si)
            assert dr.all(dr.abs(grad) > 1e-2), (transform, uv)
            assert dr.allclose(grad, fd, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize('filter_type', ['trilinear', 'anisotropic'])
def test13_filtered_lookup(variants_all_backends_once, filter_type):
    import numpy as np
    rng = np.random.default_rng(0)
    values = rng.random((64, 64, 3), dtype=np.float32)

    def load(filter_type):
        return mi.load_dict({'type': 'bitmap', 'raw': True, 'wrap_mode': 'clamp',
                             'filter_type': filter_type, 'bitmap': mi.Bitmap(values)})

    tex, ref = load(filter_type), load('bilinear')
    si = dr.zeros(mi.SurfaceInteraction3f)

    # Without a footprint, the lookup samples the finest level
    si.uv = mi.Point2f(0.3, 0.7)
    assert dr.allclose(tex.eval_3(si), ref.eval_3(si), atol=1e-5)

    # A footprint of 1/8 selects the 8x8 level, i.e. the mean of a block
    si.uv = mi.Point2f(2.5 / 8, 5.5 / 8)
    si.footprint = mi.Matrix2f([[1 / 8, 0], [0, 1 / 8]])
    block = values[40:48, 16:24].mean(axis=(0, 1))
    assert dr.allclose(tex.eval_3(si), mi.Color3f(block), atol=1e-4)
    assert dr.allclose(tex.eval_1(si), mi.luminance(mi.Color3f(block)), atol=1e-4)

    # A footprint covering the whole texture yields its mean
    si.footprint = mi.Matrix2f([[2, 0], [0, 2]])
    assert dr.allclose(tex.eval_3(si), mi.Color3f(values.mean(axis=(0, 1))), atol=1e-4)

    with pytest.raises(RuntimeError, match='max_anisotropy'):
        mi.load_dict({'type': 'bitmap', 'raw': True, 'filter_type': 'anisotropic',
                      'max_anisotropy': 32, 'bitmap': mi.Bitmap(values)})


def bc4_constant_texture(path, name, value, width, height, levels):
    """Write a BC4 texture whose texels all equal ``value`` (0-255) to a
    packed container. A BC4 block with both endpoints equal to ``value`` and
    zero indices decodes to that value everywhere."""
    pf = mi.PackedFile(path)
    pf.begin(name)
    s = pf.stream()
    s.write(b'BTEX')
    s.write_uint32(1)
    s.write_uint8(4)       # format
    s.write_uint8(0)       # sRGB
    s.write_uint8(levels)
    s.write_uint8(1)       # channels
    s.write_uint32(width)
    s.write_uint32(height)
    block = bytes([value, value, 0, 0, 0, 0, 0, 0])
    w, h = width, height
    for _ in range(levels):
        pf.write_array(block * (((w + 3) // 4) * ((h + 3) // 4)))
        w, h = max(w // 2, 1), max(h // 2, 1)
    pf.close()


@pytest.mark.parametrize('filter_type', ['bilinear', 'trilinear'])
def test14_packed_container(variants_all_rgb, tmp_path, filter_type):
    """Block-compressed textures load from a packed container, selected by
    index or name, and decode to the stored values"""
    fname = str(tmp_path / 'textures.packed')
    pf = mi.PackedFile(fname)
    pf.close()
    bc4_constant_texture(fname, 'first', 51, 8, 8, 1)

    tex = mi.load_dict({'type': 'bitmap', 'filename': fname, 'raw': True,
                        'filter_type': filter_type})
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [0.3, 0.6]
    assert dr.allclose(tex.eval_1(si), 51 / 255, atol=1e-3)
    assert dr.all(tex.resolution() == mi.ScalarVector2i(8, 8))

    with pytest.raises(Exception, match='out of range'):
        mi.load_dict({'type': 'bitmap', 'filename': fname, 'index': 1})
    with pytest.raises(Exception, match='no entry named'):
        mi.load_dict({'type': 'bitmap', 'filename': fname, 'name': 'second'})

    # A complete MIP chain is used by the trilinear filter
    fname = str(tmp_path / 'chain.packed')
    bc4_constant_texture(fname, 'chain', 102, 8, 4, 4)
    tex = mi.load_dict({'type': 'bitmap', 'filename': fname, 'raw': True,
                        'name': 'chain', 'filter_type': filter_type})
    assert dr.allclose(tex.eval_1(si), 102 / 255, atol=1e-3)


def test15_forward_ad_spectral(variants_all_ad_spectral):
    """Gradients reach the sRGB data through the spectral upsampling model"""
    import numpy as np

    def make(green):
        image = np.full((4, 4, 3), [0.2, green, 0.8], dtype=np.float32)
        return mi.load_dict({'type': 'bitmap', 'bitmap': mi.Bitmap(image),
                             'raw': False})

    si = dr.zeros(mi.SurfaceInteraction3f)
    samples = [450., 550., 600., 650.]
    si.wavelengths = [mi.Float(samples)] if mi.MI_WAVELENGTH_SAMPLES == 1 else samples
    si.uv = mi.Point2f(0.5, 0.5)

    tex = make(0.5)
    params = mi.traverse(tex)
    dr.enable_grad(params['data'])
    params.update()

    # The exposed data is the sRGB image, not the upsampling coefficients
    dr.assert_allclose(tex.eval_3(si), [0.2, 0.5, 0.8])

    value = tex.eval(si)
    seed = np.zeros((4, 4, 3), dtype=np.float32)
    seed[:, :, 1] = 1
    dr.set_grad(params['data'], mi.TensorXf(seed))
    dr.forward_to(value)

    eps = 1e-3
    finite_diff = (np.array(make(0.5 + eps).eval(si)) -
                   np.array(make(0.5 - eps).eval(si))) / (2 * eps)

    dr.assert_allclose(dr.grad(value), finite_diff, atol=1e-3)


def test16_laplacian_mip_basis(variants_all_ad_rgb):
    import numpy as np

    bmp = mi.Bitmap(np.full((4, 4, 3), 128, dtype=np.uint8))
    tex = mi.load_dict({
        'type': 'bitmap',
        'bitmap': bmp,
        'raw': True,
        'filter_type': 'trilinear',
        'mip_basis': 'laplacian',
    })

    params = mi.traverse(tex)
    assert params.flags('data') & mi.ParamFlags.NonDifferentiable
    assert not (params.flags('pyramid.0') & mi.ParamFlags.NonDifferentiable)
    assert [params[f'pyramid.{l}'].shape for l in range(3)] == [
        (4, 4, 3), (2, 2, 3), (1, 1, 3)
    ]

    dr.enable_grad(params['pyramid.0'])
    params.update()
    assert dr.grad_enabled(params['data'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [0.25, 0.25]
    dr.backward(tex.eval_3(si))
    assert dr.any(dr.grad(params['pyramid.0']).array > 0)

    dr.set_grad(params['pyramid.0'], 0.0)
    params.set_dirty('pyramid.0')
    params.update()
    dr.backward(dr.sum(params['data']))
    assert dr.all(dr.grad(params['pyramid.0']) == 1.0)

    params['data'] = dr.full(mi.TensorXf, 0.25, shape=(4, 4, 3))
    params.update()
    dr.assert_allclose(tex.eval_3(si), 0.25)

    with pytest.raises(RuntimeError, match='cannot change shape'):
        params['data'] = dr.full(mi.TensorXf, 0.25, shape=(8, 8, 3))
        params.update()
    with pytest.raises(RuntimeError, match='trilinear'):
        mi.load_dict({'type': 'bitmap', 'bitmap': bmp,
                      'filter_type': 'bilinear', 'mip_basis': 'laplacian'})
    with pytest.raises(RuntimeError, match='uint8'):
        mi.load_dict({'type': 'bitmap', 'bitmap': bmp,
                      'filter_type': 'trilinear', 'mip_basis': 'laplacian',
                      'format': 'uint8'})


def _laplacian_texture(channels=1, **overrides):
    import numpy as np

    values = np.arange(8 * 8 * channels, dtype=np.float32)
    values = (0.2 + 0.6 * values / len(values)).reshape(8, 8, channels)
    return mi.load_dict({
        "type": "bitmap", "raw": True, "data": mi.TensorXf(values),
        "filter_type": "trilinear", "mip_basis": "laplacian",
        **overrides,
    })


@pytest.mark.parametrize("filter_type", ["trilinear", "anisotropic"])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("accel", [False, True])
def test_laplacian_field_lookup(variants_all_ad_rgb, filter_type, channels, accel):
    options = dict(filter_type=filter_type, accel=accel)
    field = _laplacian_texture(channels, **options)
    ref = _laplacian_texture(channels, mip_basis="standard", **options)
    params = mi.traverse(ref)
    assert "pyramid.0" not in params
    assert not params.flags("data") & mi.ParamFlags.NonDifferentiable
    assert dr.allclose(field.mean(), ref.mean())
    assert dr.allclose(field.max(), ref.max())
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = mi.Point2f([0.23, 0.61, 0.94], [0.42, 0.15, 0.85])
    for x, y in [(0., 0.), (0.25, 0.25), (0.39, 0.11), (2., 2.)]:
        si.footprint = mi.Matrix2f([[x, 0.], [0., y]])
        a, b = field.eval_3(si), ref.eval_3(si)
        dr.assert_allclose(a, b, atol=2e-6)
        dr.assert_allclose(field.eval_1(si), ref.eval_1(si), atol=2e-6)
        dr.assert_allclose(field.eval(si), ref.eval(si), atol=2e-6)
        if channels == 1:
            dr.assert_allclose(a, mi.Color3f(field.eval_1(si)), atol=2e-6)


@pytest.mark.parametrize("level", [0, 2, 3])
def test_laplacian_filtered_gradients(variants_all_ad_rgb, level):
    field = _laplacian_texture(accel=False)
    params = mi.traverse(field)
    for i in range(4):
        dr.enable_grad(params[f"pyramid.{i}"])
    params.update()
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [0.31, 0.47]
    width = (1 << level) / 8
    si.footprint = mi.Matrix2f([[width, 0.], [0., width]])
    dr.backward(field.eval_1(si))
    for i in range(4):
        grad = dr.grad(params[f"pyramid.{i}"]).array
        # Each level depends on its own and all coarser coefficients.
        if i < level:
            assert dr.allclose(grad, 0.)
        else:
            assert dr.allclose(dr.sum(grad), 1., atol=2e-6)


def test_laplacian_field_updates(variants_all_ad_rgb):
    """A nested field propagates changes and refreshes reductions and PDFs."""
    field = _laplacian_texture()
    bsdf = mi.load_dict({"type": "diffuse", "reflectance": field})
    params = mi.traverse(bsdf)
    base = "reflectance."
    assert params.owner(base + "pyramid.3") is field
    before = mi.Float(field.pdf_position([0.0625, 0.0625]))
    assert not dr.allclose(before, 1.)
    # A base image write re-analyzes all scales. The parameter table keeps
    # valid references to every level throughout the reset.
    params[base + "data"] = dr.full(mi.TensorXf, 0.25, shape=(8, 8, 1))
    params.update()
    for i in range(3):
        assert dr.allclose(params[base + f"pyramid.{i}"], 0.)
    assert dr.allclose(params[base + "pyramid.3"], 0.25)
    assert dr.allclose(field.pdf_position([0.0625, 0.0625]), 1.)

    params[base + "pyramid.3"] = dr.full(mi.TensorXf, 0.5, shape=(1, 1, 1))
    # Add a single high-frequency feature on the finest level.
    feature = mi.TensorXf([0.25] + [0.] * 63, shape=(8, 8, 1))
    params[base + "pyramid.0"] = feature
    updates = params.update()
    assert any(obj is field and keys == {"pyramid.0", "pyramid.3"}
               for obj, keys in updates)
    assert dr.allclose(params[base + "data"], 0.5 + feature)
    assert dr.allclose(field.mean(), 0.5 + 0.25 / 64)
    assert dr.allclose(field.max(), 0.75)
    assert dr.allclose(field.pdf_position([0.0625, 0.0625]),
                       0.75 / (0.5 + 0.25 / 64))


def test_laplacian_fixed_shapes(variants_all_ad_rgb):
    # Tensor rank, spatial axes and channel count must all match. Swapping
    # width and height preserves array length but changes the basis.
    spec = dict(type="bitmap", raw=True, filter_type="trilinear",
                mip_basis="laplacian")
    field = mi.load_dict(dict(spec, data=dr.ones(mi.TensorXf, (5, 11, 1))))
    params = mi.traverse(field)
    assert [params[f"pyramid.{i}"].shape for i in range(4)] == [
        (5, 11, 1), (2, 5, 1), (1, 2, 1), (1, 1, 1)]
    for name, shape, message in [
        ("data", (5, 11), "height, width, channels"),
        ("data", (11, 5, 1), "cannot change shape"),
        ("pyramid.0", (8, 8, 1), "pyramid.0"),
        ("pyramid.1", (5, 2, 1), "pyramid.1"),
        ("pyramid.2", (1, 2, 3), "pyramid.2"),
        ("pyramid.3", (1, 1), "pyramid.3"),
    ]:
        field = mi.load_dict(dict(spec, data=dr.ones(mi.TensorXf, (5, 11, 1))))
        params = mi.traverse(field)
        params[name] = dr.ones(mi.TensorXf, shape)
        with pytest.raises(RuntimeError, match=message):
            params.update()
    with pytest.raises(RuntimeError, match="2x2"):
        mi.load_dict(dict(spec, data=dr.ones(mi.TensorXf, (1, 8, 1))))


def test_laplacian_unsupported_formats(variants_all_ad_rgb, tmp_path):
    with pytest.raises(RuntimeError, match="Invalid MIP basis"):
        _laplacian_texture(mip_basis="unknown")
    with pytest.raises(RuntimeError, match="trilinear"):
        _laplacian_texture(filter_type="nearest")
    path = str(tmp_path / "texture.packed")
    bc4_constant_texture(path, "chain", 102, 8, 4, 4)
    with pytest.raises(RuntimeError, match="Block-compressed"):
        mi.load_dict({"type": "bitmap", "filename": path, "raw": True,
                      "filter_type": "trilinear", "mip_basis": "laplacian"})


def test_laplacian_scalar(variant_scalar_rgb):
    with pytest.raises(RuntimeError, match="JIT variant"):
        _laplacian_texture()


def test_laplacian_spectral(variants_vec_backends_once_spectral):
    # A raw color field or a scalar can use the basis. A spectrally
    # upsampled bitmap has a nonlinear representation and cannot.
    with pytest.raises(RuntimeError, match="color textures in spectral"):
        _laplacian_texture(channels=3, raw=False)
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [0.25, 0.75]
    mono = _laplacian_texture(channels=1, raw=False)
    dr.assert_allclose(mono.eval(si), mi.UnpolarizedSpectrum(mono.eval_1(si)))
    raw = _laplacian_texture(channels=3)
    assert dr.all(raw.eval_3(si) > 0., axis=None)


@pytest.mark.parametrize('filter_type', ['trilinear', 'anisotropic'])
@pytest.mark.parametrize('channels', [1, 2, 3])
def test16_filtered_eval_grad(variants_all_backends_once, filter_type, channels):
    """eval_1_grad() respects the footprint across MIP levels and transforms."""
    import numpy as np
    rng = np.random.default_rng(0)
    # Keeps the normals encoded by two channels inside the unit disk
    values = rng.uniform(0.25, 0.75, (32, 32, channels)).astype(np.float32)

    transform = mi.ScalarTransform4f().rotate([0, 0, 1], 25).scale([1.4, 0.9, 1])
    bitmap = {'type': 'bitmap', 'raw': True, 'to_uv': transform,
              'wrap_mode': 'repeat', 'filter_type': filter_type,
              'bitmap': mi.Bitmap(values)}
    # The hardware lookup quantizes interpolation weights.
    tex = mi.load_dict({**bitmap, 'accel': False})
    accelerated = mi.load_dict({**bitmap, 'accel': True})

    u, v, delta = 0.32, 0.44, 1e-4
    si = dr.zeros(mi.SurfaceInteraction3f)

    def eval_at(du, dv):
        si.uv = mi.Point2f(u + du, v + dv)
        return tex.eval_1(si)

    for footprint in [mi.Matrix2f([[1 / 8, 0], [0, 1 / 8]]),
                      mi.Matrix2f([[1.5 / 8, 0], [0, 1.5 / 8]]),
                      mi.Matrix2f([[1 / 4, 0.03], [-0.02, 1 / 16]])]:
        si.footprint = footprint
        fd = mi.Vector2f((eval_at(delta, 0) - eval_at(-delta, 0)) / (2 * delta),
                         (eval_at(0, delta) - eval_at(0, -delta)) / (2 * delta))
        si.uv = mi.Point2f(u, v)
        grad = tex.eval_1_grad(si)
        assert dr.all(dr.abs(grad) > 1e-3)
        assert dr.allclose(grad, fd, rtol=1e-2, atol=1e-3)
        dr.assert_allclose(accelerated.eval_1_grad(si), grad, atol=1e-6)


def test17_filtered_eval_grad_ad(variants_all_ad_rgb):
    """Derivatives of eval_1_grad() reach the footprint-selected MIP level."""
    import numpy as np
    bmp = mi.Bitmap(np.full((4, 4, 1), 0.5, dtype=np.float32))
    tex = mi.load_dict({'type': 'bitmap', 'bitmap': bmp, 'raw': True,
                        'filter_type': 'trilinear'})
    params = mi.traverse(tex)
    dr.enable_grad(params['data'])
    params.update()

    # A footprint of 1/2 selects the 2x2 level
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.uv = [0.3, 0.4]
    si.footprint = mi.Matrix2f([[0.5, 0], [0, 0.5]])
    dr.backward(dr.sum(tex.eval_1_grad(si)))

    # Each 2x2 base-level block averages into one 2x2-level texel
    g = np.array(dr.grad(params['data']))[..., 0]
    assert np.any(g != 0) and np.allclose(g, np.kron(g[::2, ::2], np.ones((2, 2))))
