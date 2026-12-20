"""Indexed Sobol sequence, replay and address bounds on CUDA."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest


_LAST = (1 << 32) - 1


def _sampler(count, **props):
    sampler = mi.load_dict(dict(type="indexed_sobol", sample_count=count, **props))
    sampler.set_samples_per_wavefront(count)
    return sampler


def _point(sampler):
    u = sampler.next_1d()
    v = sampler.next_2d()
    return dr.ravel(mi.Vector3f(u, v.x, v.y))


def test_independent_dimension_shifts(variant_cuda_ad_rgb):
    # A dimension key with only an additive stride pairs the first digits
    # across dimensions. Check the first point of 16384 different pixels.
    s = _sampler(1)
    s.seed(7935539, 16384)
    pattern = mi.UInt32(0)
    for d in range(8):
        pattern |= mi.UInt32(s.next_1d() >= .5) << d
    np.testing.assert_array_equal(np.unique(np.asarray(pattern)), np.arange(256))


@pytest.mark.parametrize("offset", [0, 32768, 65280])
def test_first_pair_dyadic_cells(variant_cuda_ad_rgb, offset):
    s = _sampler(256, sample_offset=offset)
    s.seed(911, 17 * 256)
    x, y = np.asarray(s.next_2d()).reshape(2, 17, 256)
    for k in range(9):
        w, h = 1 << k, 256 >> k
        bins = (x * w).astype(int) * h + (y * h).astype(int)
        np.testing.assert_array_equal(np.sort(bins), np.tile(np.arange(256), (17, 1)))


def test_interleaved_frozen_tiles(variant_cuda_ad_rgb):
    # Alternate independent views, return to earlier strips, and move
    # offsets independently. No operation should depend on the last draw.
    width, height, x, cols, rows = 23, 11, 5, 13, 3
    s = _sampler(4, film_width=width, film_height=height,
                 tile_width=cols, tile_height=rows, origin_x=x)
    params = mi.traverse(s)

    def render(seed):
        copy = s.clone()
        copy.seed(seed, rows * cols * 4)
        return _point(copy)

    replay = dr.freeze(render, state_fn=lambda *_: s)
    reference = {}
    for root in (11, 129):
        full = _sampler(128)
        full.seed(root, width * height * 128)
        reference[root] = np.array(_point(full)).reshape(height, width, 128, 3)
    assert not np.array_equal(reference[11], reference[129])
    for root in (11, 129, 11):
        seed = dr.opaque(mi.UInt32, root)
        for y, first in ((0, 0), (8, 0), (8, 124), (2, 60), (0, 0)):
            params.update({"origin_y": y, "sample_offset": dr.opaque(mi.UInt32, first)})
            actual = np.array(replay(seed)).reshape(rows, cols, 4, 3)
            expected = reference[root][y:y + rows, x:x + cols, first:first + 4]
            np.testing.assert_array_equal(actual, expected)
    # A view can hold a fork or clone while its sibling continues replaying.
    for sibling in (s.fork(), s.clone()):
        mi.traverse(sibling).update({"origin_y": 8, "sample_offset": mi.UInt32(60)})
        sibling.seed(129, rows * cols * 4)
        actual = np.array(_point(sibling)).reshape(rows, cols, 4, 3)
        np.testing.assert_array_equal(actual, reference[129][8:, x:x + cols, 60:64])
        original = np.array(replay(dr.opaque(mi.UInt32, 11))).reshape(rows, cols, 4, 3)
        np.testing.assert_array_equal(original, reference[11][:rows, x:x + cols, :4])
    assert replay.n_recordings == 1


@pytest.mark.parametrize("offset", [32, 65528, 1 << 23, _LAST - 31])
def test_advances_masks_and_fallback(variant_cuda_ad_rgb, offset):
    # A direct advance can cross the table boundary. It must use the
    # stride of the seeded pass, including after a configuration edit.
    s = _sampler(16, sample_offset=offset, seed=19)
    s.seed(11, 16 * 23)
    clone = s.clone()
    active = dr.arange(mi.UInt32, 16 * 23) % 3 != 0
    for dim in range(130):
        masked, whole = s.next_1d(active), clone.next_1d()
        if dim in (0, 127, 128, 129):
            values = np.array(whole)
            assert ((values >= 0.) & (values < 1.)).all()
            np.testing.assert_array_equal(np.asarray(masked), np.where(np.asarray(active), values, 0.))
    s.set_samples_per_wavefront(8)
    s.advance()
    expected = _sampler(16, sample_offset=offset + 16)
    expected.seed(30, 16 * 23)
    advanced = np.array(_point(s))
    np.testing.assert_array_equal(advanced, np.asarray(_point(expected)))
    if offset + 16 >= 65536:
        wrapped = _sampler(16, sample_offset=(offset + 16) % 65536)
        wrapped.seed(30, 16 * 23)
        assert not np.array_equal(advanced, np.asarray(_point(wrapped)))
    if offset == _LAST - 31:
        s.advance()
        with pytest.raises(RuntimeError, match="sample range"):
            s.next_1d()


def test_reject_incomplete_or_overflowing_tiles(variant_cuda_ad_rgb):
    for props in (dict(origin_y=1), dict(film_width=4, tile_width=3, origin_x=2),
                  dict(film_width=4, tile_height=2), dict(film_width=4, film_height=2),
                  dict(film_width=4, origin_y=1 << 30),
                  dict(film_width=4, film_height=3, tile_height=2, origin_y=2),
                  dict(sample_offset=_LAST - 2)):
        with pytest.raises(RuntimeError, match="Indexed Sobol"):
            _sampler(4, **props)
    s = _sampler(4, film_width=4, origin_y=(1 << 30) - 1)
    assert "origin_y" not in mi.traverse(s)
    for width in (20, 32):
        with pytest.raises(RuntimeError, match="tile extent"):
            s.seed(1, width)


def test_pending_edits_and_rollback(variant_cuda_ad_rgb):
    last_y = (1 << 30) - 1
    s = _sampler(4, film_width=4, film_height=1 << 30, tile_height=1,
                 origin_y=last_y, sample_offset=_LAST - 3)
    s.seed(7, 16)
    good = np.array(_point(s))
    for row, offset in ((0, mi.UInt32(_LAST)), (last_y + 1, mi.UInt32(0)), (0, mi.UInt32(1, 2))):
        params = mi.traverse(s)
        params["sample_offset"] = offset
        params["origin_y"] = row
        # A partially edited traversal cannot change the live sequence.
        s.seed(7, 16)
        np.testing.assert_array_equal(np.asarray(_point(s)), good)
        with pytest.raises(RuntimeError, match="origin or sample range"):
            params.update()
        restored = mi.traverse(s)
        assert int(restored["origin_y"]) == last_y
        np.testing.assert_array_equal(np.asarray(restored["sample_offset"]), [_LAST - 3])
    with pytest.raises(RuntimeError, match="sample range"):
        s.set_sample_count(5)
    assert s.sample_count() == 4


def test_frozen_advance_range(variant_cuda_ad_rgb):
    # An extra unvalidated pass would wrap when the replay offset moves
    # to the last legal group. Reject it while recording.
    s = _sampler(8)
    s.set_samples_per_wavefront(4)

    def replay(seed):
        c = s.clone()
        c.seed(seed, 4)
        a = _point(c)
        c.advance()
        return a, _point(c)

    frozen = dr.freeze(replay, state_fn=lambda *_: s)
    for first in (0, _LAST - 7, 0):
        mi.traverse(s).update({"sample_offset": dr.opaque(mi.UInt32, first)})
        parts = frozen(dr.opaque(mi.UInt32, 7))
        expected = _sampler(8, sample_offset=first)
        expected.seed(7, 8)
        np.testing.assert_array_equal(np.concatenate([np.array(v) for v in parts]),
                                      np.asarray(_point(expected)))
    assert frozen.n_recordings == 1
    s = _sampler(4)
    # dr.freeze wraps an exception raised while recording. Verify the
    # originating sampler error before it crosses that boundary.
    failures = []

    def overflow(seed):
        try:
            return replay(seed)
        except RuntimeError as exc:
            failures.append(str(exc))
            raise

    invalid = dr.freeze(overflow, state_fn=lambda *_: s)
    with pytest.raises(RuntimeError):
        invalid(dr.opaque(mi.UInt32, 7))
    assert len(failures) == 1 and "sample range" in failures[0]
