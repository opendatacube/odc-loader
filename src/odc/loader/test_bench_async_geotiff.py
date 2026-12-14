# pylint: disable=missing-function-docstring,missing-module-docstring,too-many-locals
"""
Manual cloud COG benchmark comparing ``rio`` vs ``async-geotiff`` drivers.

Run manually with:
    ODC_RUN_BENCH=1 uv run python -m pytest src/odc/loader/test_bench_async_geotiff.py -s
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Literal

import dask
import numpy as np
import pytest
from affine import Affine
from numpy.testing import assert_array_equal
from odc.geo.geobox import GeoBox, GeoboxTiles

async_geotiff = pytest.importorskip("async_geotiff")

from ._async_geotiff import AsyncGeoTiffDriver, clear_caches  # noqa: E402
from ._builder import chunked_load  # noqa: E402
from ._driver import reader_driver  # noqa: E402
from ._reader import resolve_load_cfg  # noqa: E402
from ._rio import configure_rio  # noqa: E402
from .types import (  # noqa: E402
    RasterBandMetadata,
    RasterGroupMetadata,
    RasterSource,
    ReaderDriver,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("ODC_RUN_BENCH"),
    reason="Set ODC_RUN_BENCH=1 to run cloud COG benchmark",
)

# Item: https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_55GDN_20260920_0_L2A
_ITEM_BASE = (
    "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
    "sentinel-s2-l2a-cogs/55/G/DN/2026/9/S2B_55GDN_20260920_0_L2A"
)
_ASSETS = {
    "red": f"{_ITEM_BASE}/B04.tif",
    "green": f"{_ITEM_BASE}/B03.tif",
    "blue": f"{_ITEM_BASE}/B02.tif",
    "nir": f"{_ITEM_BASE}/B08.tif",
}
_SRC_GBOX = GeoBox(
    (10980, 10980),
    Affine(10.0, 0.0, 399960.0, 0.0, -10.0, 5300020.0),
    "EPSG:32755",
)


def _run_case(
    driver_name: str,
    gbox: GeoBox,
    bands: list[str],
    *,
    resampling: str = "nearest",
    pool: int | None = None,
    chunks: dict[str, int | Literal["auto"]] | None = None,
) -> tuple[float, dict[str, np.ndarray]]:
    band_meta = {b: RasterBandMetadata(data_type="uint16", nodata=0) for b in bands}
    template = RasterGroupMetadata({(b, 1): m for b, m in band_meta.items()})
    load_cfg = resolve_load_cfg(band_meta, resampling=resampling)
    srcs = [{b: RasterSource(_ASSETS[b], meta=m) for b, m in band_meta.items()}]
    tss = [datetime(2026, 9, 20, 0, 8, 48)]

    if chunks is not None and "y" in chunks and "x" in chunks:
        cy, cx = int(chunks["y"]), int(chunks["x"])
        gbt = GeoboxTiles(gbox, (cy, cx))
    else:
        gbt = GeoboxTiles(gbox, gbox.shape.yx)

    tyx_bins = {(0, yi, xi): [0] for yi, xi in np.ndindex(gbt.shape.yx)}

    rdr: ReaderDriver
    if driver_name == "rio":
        configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})
        rdr = reader_driver(driver_name)
    else:
        clear_caches()
        rdr = AsyncGeoTiffDriver(store_options={"skip_signature": True})

    env = rdr.capture_env()

    t0 = time.perf_counter()
    ds = chunked_load(
        load_cfg,
        template,
        srcs,
        tyx_bins,
        gbt,
        tss,
        env,
        rdr,
        chunks=chunks,
        pool=pool,
    )
    if chunks is not None:
        (ds,) = dask.compute(ds, scheduler="threads")
    arrays = {b: ds[b].values for b in bands}
    elapsed = time.perf_counter() - t0
    return elapsed, arrays


def test_benchmark_sentinel2_cog() -> None:
    win_gbox = _SRC_GBOX[2048:4096, 2048:4096]
    ovr_gbox = _SRC_GBOX.zoom_out(4)
    wgs84_gbox = GeoBox.from_bbox(
        win_gbox.extent.to_crs("EPSG:4326").boundingbox,
        crs="EPSG:4326",
        shape=(1024, 1024),
    )

    scenarios: list[
        tuple[
            str,
            GeoBox,
            list[str],
            str,
            int | None,
            dict[str, int | Literal["auto"]] | None,
        ]
    ] = [
        ("10m 2048x2048 1-band sync", win_gbox, ["red"], "nearest", None, None),
        (
            "10m 2048x2048 4-band pool=4",
            win_gbox,
            ["red", "green", "blue", "nir"],
            "nearest",
            4,
            None,
        ),
        (
            "10m 2048x2048 4-band dask 512x512",
            win_gbox,
            ["red", "green", "blue", "nir"],
            "nearest",
            None,
            {"x": 512, "y": 512},
        ),
        (
            "40m ovr 2745x2745 4-band pool=4",
            ovr_gbox,
            ["red", "green", "blue", "nir"],
            "nearest",
            4,
            None,
        ),
        (
            "4326 1024x1024 bilinear 4-band pool=4",
            wgs84_gbox,
            ["red", "green", "blue", "nir"],
            "bilinear",
            4,
            None,
        ),
    ]

    rows: list[tuple[str, float, float, float]] = []
    for name, gbox, bands, resampling, pool, chunks in scenarios:
        t_rio, arr_rio = _run_case(
            "rio", gbox, bands, resampling=resampling, pool=pool, chunks=chunks
        )
        t_ag, arr_ag = _run_case(
            "async-geotiff",
            gbox,
            bands,
            resampling=resampling,
            pool=pool,
            chunks=chunks,
        )
        for b in bands:
            assert_array_equal(arr_ag[b], arr_rio[b])
        rows.append((name, t_rio, t_ag, t_rio / t_ag))

    print("\n\n=== Sentinel-2 Cloud COG Benchmark (S2B_55GDN_20260920_0_L2A) ===")
    print(f"{'Scenario':<40} {'rio (s)':>9} {'async-gt (s)':>13} {'speedup':>9}")
    print("-" * 74)
    for name, t_rio, t_ag, speedup in rows:
        print(f"{name:<40} {t_rio:9.3f} {t_ag:13.3f} {speedup:8.2f}x")
