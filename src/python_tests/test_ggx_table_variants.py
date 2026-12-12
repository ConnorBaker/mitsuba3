"""A cached GGX lookup must be valid after switching the active backend."""

import drjit as dr
import mitsuba as mi
import pytest


def test_ggx_lookup_survives_variant_roundtrip(variant_scalar_rgb):
    from mitsuba.python.ad.bsdfs.tables.precompute import fetch_table

    variants = ["scalar_rgb"]
    for variant in ("llvm_ad_rgb", "cuda_ad_rgb"):
        if variant not in mi.variants():
            continue
        backend = dr.JitBackend.LLVM if variant.startswith("llvm") else dr.JitBackend.CUDA
        if dr.has_backend(backend):
            variants.append(variant)
    if len(variants) == 1:
        pytest.skip("requires a second backend")

    saved = {}
    for variant in variants + variants[::-1]:
        with mi.variant_context(variant):
            table = fetch_table("ggx_E")
            assert isinstance(table, mi.Texture2f)
            v = table.eval([mi.Float(.25), mi.Float(.5)])[0]
            assert dr.all(dr.isfinite(v))
            if variant in saved:
                assert table is saved[variant]
            saved[variant] = table
