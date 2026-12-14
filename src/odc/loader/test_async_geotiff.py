# pylint: disable=missing-function-docstring,missing-module-docstring,too-many-statements,too-many-locals
from __future__ import annotations

import pathlib
import pickle
from datetime import datetime
from unittest.mock import patch

import dask
import numpy as np
import pytest
import xarray as xr
from numpy import ma
from numpy.testing import assert_array_equal
from odc.geo.geobox import GeoBox, GeoboxTiles
from odc.geo.xr import write_cog, xr_zeros

async_geotiff = pytest.importorskip("async_geotiff")
obstore = pytest.importorskip("obstore")

from obstore.store import MemoryStore  # noqa: E402

from ._async_geotiff import (  # noqa: E402
    _GEOTIFF_CACHE,
    AsyncGeoTiffDriver,
    AsyncGeoTiffReader,
    LoadContext,
    async_geotiff_read,
    clear_caches,
    run_on_loop,
)
from ._builder import chunked_load  # noqa: E402
from ._fuser import fuser_for_nodata  # noqa: E402
from ._reader import ReaderDaskAdaptor, resolve_load_cfg  # noqa: E402
from ._rio import rio_read  # noqa: E402
from .types import (  # noqa: E402
    RasterBandMetadata,
    RasterGroupMetadata,
    RasterLoadParams,
    RasterSource,
)


@pytest.fixture(autouse=True)
def _clean_caches() -> None:
    clear_caches()


def _write_cog(path: pathlib.Path, data: xr.DataArray, **cog_opts) -> pathlib.Path:
    write_cog(data, str(path), **cog_opts)
    return path


def test_async_geotiff_read_basic(tmp_path: pathlib.Path) -> None:
    gbox = GeoBox.from_bbox((-180, -90, 180, 90), shape=(160, 320), tight=True)
    non_zeros_roi = np.s_[30:47, 190:210]

    xx = xr_zeros(gbox, dtype="int16")
    xx.values[non_zeros_roi] = 333
    cfg = RasterLoadParams()

    cog_path = _write_cog(tmp_path / "test with spaces.tif", xx, compress=None)

    for uri in (str(cog_path), cog_path.as_uri()):
        src = RasterSource(uri)

        roi, pix = async_geotiff_read(src, cfg, gbox)
        assert gbox[roi] == gbox
        assert pix.shape == gbox.shape
        assert_array_equal(pix, xx.values)

        # Going via AsyncGeoTiffDriver should be identical
        drv = AsyncGeoTiffDriver()
        load_state = drv.new_load(gbox)
        with drv.restore_env(drv.capture_env(), load_state) as ctx:
            rdr = drv.open(src, ctx)
            _roi, _pix = rdr.read(cfg, gbox)
            assert roi == _roi
            assert_array_equal(pix, _pix)
        drv.finalise_load(load_state)

        # Read sub-window
        _gbox = gbox[non_zeros_roi]
        roi, pix = async_geotiff_read(src, cfg, _gbox)
        assert _gbox[roi] == _gbox
        assert pix.shape == _gbox.shape
        assert (pix == 333).all()
        assert_array_equal(pix, xx.values[non_zeros_roi])

        # Completely non-overlapping destination geobox
        outside_gbox = GeoBox.from_bbox(
            (190, 10, 210, 30), shape=(16, 16), crs="EPSG:4326", tight=True
        )
        roi, pix = async_geotiff_read(src, cfg, outside_gbox)
        assert roi == (slice(0, 0), slice(0, 0))
        assert pix.shape == (0, 0)


def test_async_geotiff_nodata_and_dtype(tmp_path: pathlib.Path) -> None:
    gbox = GeoBox.from_bbox((-180, -90, 180, 90), shape=(160, 320), tight=True)
    non_zeros_roi = np.s_[30:47, 190:210]

    xx = xr_zeros(gbox, dtype="int16")
    xx.values[non_zeros_roi] = 333
    cog_path = _write_cog(tmp_path / "nodata.tif", xx, compress=None)
    src = RasterSource(cog_path.as_uri())

    # in-place dst + dtype change to float32 + remap nodata to nan
    _cfg = RasterLoadParams(src_nodata_fallback=0)
    expect = xx.values.astype("float32")
    expect[xx.values == 0] = np.nan
    _dst = np.ones(gbox.shape, dtype="float32")
    roi, pix = async_geotiff_read(src, _cfg, gbox, dst=_dst)
    assert roi == (slice(0, 160), slice(0, 320))
    assert pix.dtype == _dst.dtype
    assert_array_equal(expect, pix)
    assert np.nansum(pix) == xx.values.sum()

    # in-place dst + remap nodata 0 -> -99
    _cfg = RasterLoadParams(src_nodata_fallback=0, fill_value=-99)
    expect = xx.values.copy()
    expect[xx.values == 0] = -99
    _dst = np.ones(gbox.shape, dtype=xx.dtype)
    roi, pix = async_geotiff_read(src, _cfg, gbox, dst=_dst)
    assert pix.dtype == _dst.dtype
    assert_array_equal(expect, pix)
    assert ma.masked_equal(pix, -99).sum() == xx.values.sum()

    # src_nodata_override
    xx_with_nd = xx.copy()
    xx_with_nd.attrs["nodata"] = 999
    cog_nd = _write_cog(tmp_path / "override.tif", xx_with_nd, compress=None)
    _cfg_ovr = RasterLoadParams(src_nodata_override=0, fill_value=-1)
    _, pix_ovr = async_geotiff_read(RasterSource(cog_nd.as_uri()), _cfg_ovr, gbox)
    assert (pix_ovr[xx.values == 0] == -1).all()

    # smaller src than dst (float32 with nan)
    _roi = np.s_[2:-2, 3:-5]
    _xx = xx.astype("float32").where(xx != 0, np.nan)[_roi]
    cog_small_f = _write_cog(
        tmp_path / "small_f.tif", _xx, compress=None, overview_levels=[]
    )
    roi, pix = async_geotiff_read(
        RasterSource(cog_small_f.as_uri()), RasterLoadParams(), gbox
    )
    assert pix.shape == gbox[roi].shape
    assert gbox[roi] != gbox
    assert (gbox[roi] | gbox) == gbox
    assert_array_equal(pix, _xx.values)

    # smaller src than dst, no src nodata, yes dst nodata + non-pasting path
    _xx_int = xx[_roi]
    cog_small_i = _write_cog(
        tmp_path / "small_i.tif", _xx_int, compress=None, overview_levels=[]
    )
    _cfg_fill = RasterLoadParams(fill_value=-99)
    src_small_i = RasterSource(cog_small_i.as_uri())

    roi, pix = async_geotiff_read(src_small_i, _cfg_fill, gbox)
    assert_array_equal(pix, _xx_int.values)

    _gbox = gbox.zoom_out(1.3)
    roi_ag, pix_ag = async_geotiff_read(src_small_i, _cfg_fill, _gbox)
    roi_rio, pix_rio = rio_read(src_small_i, _cfg_fill, _gbox)
    assert roi_ag == roi_rio
    assert_array_equal(pix_ag, pix_rio)


@pytest.mark.parametrize("shrink", [1.0, 1.3, 2.0, 3.0, 4.0, 8.0])
@pytest.mark.parametrize("use_overviews", [True, False])
def test_async_geotiff_overviews_parity(
    tmp_path: pathlib.Path, shrink: float, use_overviews: bool
) -> None:
    gbox = GeoBox.from_bbox((-180, -90, 180, 90), shape=(512, 512), tight=True)
    xx = xr_zeros(gbox, dtype="int16")
    y_idx, x_idx = np.indices((512, 512))
    xx.values[:] = (y_idx * 3 + x_idx).astype("int16")

    cog_path = _write_cog(
        tmp_path / "ovr.tif", xx, compress=None, overview_levels=[2, 4, 8]
    )
    src = RasterSource(cog_path.as_uri())
    cfg = RasterLoadParams(use_overviews=use_overviews)
    dst_gbox = gbox if shrink == 1.0 else gbox.zoom_out(shrink)

    roi_ag, pix_ag = async_geotiff_read(src, cfg, dst_gbox)
    roi_rio, pix_rio = rio_read(src, cfg, dst_gbox)
    assert roi_ag == roi_rio
    assert_array_equal(pix_ag, pix_rio)


@pytest.mark.parametrize("resampling", ["nearest", "bilinear", "cubic", "average"])
def test_async_geotiff_resampling_parity(
    tmp_path: pathlib.Path, resampling: str
) -> None:
    gbox = GeoBox.from_bbox((-180, -90, 180, 90), shape=(128, 128), tight=True)
    xx = xr_zeros(gbox, dtype="float32")
    y_idx, x_idx = np.indices((128, 128))
    xx.values[:] = (np.sin(y_idx / 8.0) + np.cos(x_idx / 8.0)).astype("float32")

    cog_path = _write_cog(
        tmp_path / "resample.tif", xx, compress=None, overview_levels=[]
    )
    src = RasterSource(cog_path.as_uri())
    cfg = RasterLoadParams(dtype="float32", resampling=resampling)
    dst_gbox = gbox.zoom_out(1.7)

    roi_ag, pix_ag = async_geotiff_read(src, cfg, dst_gbox)
    roi_rio, pix_rio = rio_read(src, cfg, dst_gbox)
    assert roi_ag == roi_rio
    assert_array_equal(pix_ag, pix_rio)


@pytest.mark.parametrize("resampling", ["nearest", "bilinear", "cubic"])
@pytest.mark.parametrize("dims", [("y", "x", "band"), ("band", "y", "x")])
def test_async_geotiff_rgb_multiband(
    tmp_path: pathlib.Path, resampling: str, dims: tuple[str, ...]
) -> None:
    gbox = GeoBox.from_bbox((-180, -90, 180, 90), shape=(256, 256), tight=True)
    xx = xr_zeros(gbox, dtype="uint8")
    xx.values[30:47, 90:110] = 255
    xx = xx.expand_dims("band", 2)
    xx = xr.concat([xx, xx * 0 + 10, xx * 0 + 20], "band").assign_coords(
        band=["r", "g", "b"]
    )

    cfg = RasterLoadParams(dtype="uint8", dims=dims, resampling=resampling)
    gbox2 = gbox.zoom_to(119)

    cog_path = _write_cog(
        tmp_path / "rgb.tif", xx, compress=None, overview_levels=[2, 4]
    )
    src = RasterSource(
        cog_path.as_uri(),
        band=0,
        meta=RasterBandMetadata(cfg.dtype, dims=cfg.dims),
    )

    for gb in (gbox, gbox2):
        roi_ag, pix_ag = async_geotiff_read(src, cfg, gb)
        roi_rio, pix_rio = rio_read(src, cfg, gb)
        assert roi_ag == roi_rio
        assert_array_equal(pix_ag, pix_rio)

        if src.ydim == 1:
            _dst_ag = np.zeros((3, *gb.shape.yx), dtype=pix_ag.dtype)
            _dst_rio = np.zeros((3, *gb.shape.yx), dtype=pix_ag.dtype)
        else:
            _dst_ag = np.zeros((*gb.shape.yx, 3), dtype=pix_ag.dtype)
            _dst_rio = np.zeros((*gb.shape.yx, 3), dtype=pix_ag.dtype)

        _roi_ag, pix2_ag = async_geotiff_read(src, cfg, gb, dst=_dst_ag)
        _roi_rio, pix2_rio = rio_read(src, cfg, gb, dst=_dst_rio)
        assert _roi_ag == _roi_rio
        assert_array_equal(pix2_ag, pix2_rio)

        roi_s_ag, pix_s_ag = async_geotiff_read(src, cfg, gb, selection=np.s_[:2])
        roi_s_rio, pix_s_rio = rio_read(src, cfg, gb, selection=np.s_[:2])
        assert roi_s_ag == roi_s_rio
        assert_array_equal(pix_s_ag, pix_s_rio)


def test_async_geotiff_cross_crs_and_fuse_parity(tmp_path: pathlib.Path) -> None:
    FILL = 1
    DATA_A = 100
    DATA_B = 200

    gbox_a = GeoBox.from_bbox(
        (166000, 0, 566000, 500000), crs="EPSG:32630", resolution=10000
    )
    gbox_b = GeoBox.from_bbox(
        (366000, 0, 834000, 500000), crs="EPSG:32630", resolution=10000
    )

    a_4326 = gbox_a.extent.to_crs("EPSG:4326").boundingbox
    b_4326 = gbox_b.extent.to_crs("EPSG:4326").boundingbox
    dst_gbox = GeoBox.from_bbox(
        (
            min(a_4326.left, b_4326.left),
            min(a_4326.bottom, b_4326.bottom),
            max(a_4326.right, b_4326.right),
            max(a_4326.top, b_4326.top),
        ),
        crs="EPSG:4326",
        resolution=0.1,
    )

    src_a = xr_zeros(gbox_a, dtype="uint16")
    src_a.values[:] = DATA_A
    src_a.values[:, 28:] = FILL

    src_b = xr_zeros(gbox_b, dtype="uint16")
    src_b.values[:] = DATA_B
    src_b.values[:, :15] = FILL

    band_meta = RasterBandMetadata(data_type="uint16", nodata=FILL)
    cfg = resolve_load_cfg({"qa_pixel": band_meta})["qa_pixel"]
    assert isinstance(cfg, RasterLoadParams)
    cfg = cfg.patch(src_nodata_fallback=FILL)

    mosaic_ag = np.full(dst_gbox.shape, FILL, dtype="uint16")
    mosaic_rio = np.full(dst_gbox.shape, FILL, dtype="uint16")
    fuser = fuser_for_nodata(FILL)

    for idx, src_data in enumerate((src_a, src_b)):
        cog = _write_cog(
            tmp_path / f"scene_{idx}.tif", src_data, compress=None, overview_levels=[]
        )
        src = RasterSource(cog.as_uri())

        roi_ag, pix_ag = async_geotiff_read(src, cfg, dst_gbox)
        if pix_ag.size > 0:
            fuser(mosaic_ag[roi_ag], pix_ag)

        roi_rio, pix_rio = rio_read(src, cfg, dst_gbox)
        if pix_rio.size > 0:
            fuser(mosaic_rio[roi_rio], pix_rio)

    assert int((mosaic_ag == DATA_A).sum()) > 0
    assert int((mosaic_ag == DATA_B).sum()) > 0
    assert int((mosaic_ag == 0).sum()) == 0
    assert_array_equal(mosaic_ag, mosaic_rio)


def test_async_geotiff_custom_store(tmp_path: pathlib.Path) -> None:
    gbox = GeoBox.from_bbox((-10, -10, 10, 10), shape=(64, 64), tight=True)
    xx = xr_zeros(gbox, dtype="uint16")
    xx.values[10:20, 15:25] = 42

    cog_path = _write_cog(tmp_path / "mem.tif", xx, compress=None)
    mem_store = MemoryStore()
    obstore.put(mem_store, "prefix/mem.tif", cog_path.read_bytes())

    drv = AsyncGeoTiffDriver(
        store=mem_store,
        path_from_href=lambda uri: uri.removeprefix("mem://"),
    )
    src = RasterSource("mem://prefix/mem.tif")
    cfg = RasterLoadParams(dtype="uint16")

    load_state = drv.new_load(gbox)
    with drv.restore_env(drv.capture_env(), load_state) as ctx:
        rdr = drv.open(src, ctx)
        roi, pix = rdr.read(cfg, gbox)
    drv.finalise_load(load_state)

    assert roi == (slice(0, 64), slice(0, 64))
    assert_array_equal(pix, xx.values)


def test_async_geotiff_unhappy_paths(tmp_path: pathlib.Path) -> None:
    gbox = GeoBox.from_bbox((-180, -90, 180, 90), shape=(64, 64), tight=True)
    xx = xr_zeros(gbox, dtype="int16")
    cog_path = _write_cog(tmp_path / "unhappy.tif", xx, compress=None)

    # Bad band query raises ValueError even when fail_on_error=False
    for fail_on_error in (True, False):
        cfg = RasterLoadParams(fail_on_error=fail_on_error)
        with pytest.raises(ValueError):
            async_geotiff_read(RasterSource(cog_path.as_uri(), band=3), cfg, gbox)

    # Subdataset not supported
    with pytest.raises(NotImplementedError):
        async_geotiff_read(
            RasterSource(cog_path.as_uri(), subdataset="band_1"),
            RasterLoadParams(),
            gbox,
        )

    # Missing file raises when fail_on_error=True
    missing = RasterSource((tmp_path / "no-such.tif").as_uri())
    with pytest.raises(Exception):
        async_geotiff_read(
            missing, RasterLoadParams(dtype="int16", fail_on_error=True), gbox
        )

    # Missing file suppressed when fail_on_error=False
    cfg_ignore = RasterLoadParams(dtype="int16", fail_on_error=False)
    roi, yy = async_geotiff_read(missing, cfg_ignore, gbox)
    assert yy.shape == (0, 0)
    assert yy.dtype == "int16"
    assert roi == (slice(0, 0), slice(0, 0))

    roi, yy = async_geotiff_read(missing, cfg_ignore, gbox, dst=xx.data)
    assert yy.shape == (0, 0)
    assert yy.dtype == "int16"
    assert roi == (slice(0, 0), slice(0, 0))

    # Re-entrant run_on_loop check
    async def _reentrant() -> None:
        async def _inner() -> int:
            return 1

        run_on_loop(_inner())

    with pytest.raises(RuntimeError, match="background event loop"):
        run_on_loop(_reentrant())


def test_async_geotiff_chunked_load_and_dask(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gbox = GeoBox.from_bbox((-180, -90, 180, 90), shape=(128, 128), tight=True)
    xx = xr_zeros(gbox, dtype="int16")
    xx.values[20:40, 50:70] = 777
    cog_path = _write_cog(tmp_path / "chunked.tif", xx, compress=None)

    meta = RasterBandMetadata(data_type="int16", nodata=0)
    template = RasterGroupMetadata({("b", 1): meta})
    load_cfg = resolve_load_cfg({"b": meta})
    srcs = [{"b": RasterSource(cog_path.as_uri(), meta=meta)}]
    tss = [datetime(2025, 1, 1)]
    gbt = GeoboxTiles(gbox, (64, 64))
    tyx_bins = {
        (0, 0, 0): [0],
        (0, 0, 1): [0],
        (0, 1, 0): [0],
        (0, 1, 1): [0],
    }

    drv_ag = AsyncGeoTiffDriver()
    env_ag = drv_ag.capture_env()

    # Direct synchronous
    ds_sync = chunked_load(load_cfg, template, srcs, tyx_bins, gbt, tss, env_ag, drv_ag)
    assert_array_equal(ds_sync["b"].values[0], xx.values)

    # Threaded pool
    ds_pool = chunked_load(
        load_cfg, template, srcs, tyx_bins, gbt, tss, env_ag, drv_ag, pool=4
    )
    assert_array_equal(ds_pool["b"].values[0], xx.values)

    # Dask "mem" mode
    monkeypatch.setenv("ODC_STAC_DASK_MODE", "mem")
    ds_dask_mem = chunked_load(
        load_cfg,
        template,
        srcs,
        tyx_bins,
        gbt,
        tss,
        env_ag,
        drv_ag,
        chunks={"x": 64, "y": 64},
    )
    (ds_dask_mem_computed,) = dask.compute(ds_dask_mem, scheduler="threads")
    assert_array_equal(ds_dask_mem_computed["b"].values[0], xx.values)

    # Dask "concurrency" mode
    monkeypatch.setenv("ODC_STAC_DASK_MODE", "concurrency")
    ds_dask_conc = chunked_load(
        load_cfg,
        template,
        srcs,
        tyx_bins,
        gbt,
        tss,
        env_ag,
        drv_ag,
        chunks={"x": 64, "y": 64},
    )
    (ds_dask_conc_computed,) = dask.compute(ds_dask_conc, scheduler="threads")
    assert_array_equal(ds_dask_conc_computed["b"].values[0], xx.values)

    # Explicit ReaderDaskAdaptor
    adaptor = ReaderDaskAdaptor(drv_ag, env_ag)
    ctx = drv_ag.new_load(gbox, chunks={"x": 64, "y": 64})
    cfg_b = load_cfg["b"]
    assert isinstance(cfg_b, RasterLoadParams)
    tile_gbox = gbt[0, 0]
    assert isinstance(tile_gbox, GeoBox)
    fut = adaptor.open(srcs[0]["b"], cfg_b, ctx, layer_name="b", idx=0).read(
        tile_gbox, idx=(0, 0, 0)
    )
    roi, pix = fut.compute(scheduler="synchronous")
    assert roi == (slice(0, 64), slice(0, 64))
    assert_array_equal(pix, xx.values[:64, :64])


def test_async_geotiff_pickle_and_cache(tmp_path: pathlib.Path) -> None:
    gbox = GeoBox.from_bbox((-180, -90, 180, 90), shape=(128, 128), tight=True)
    xx = xr_zeros(gbox, dtype="int16")
    xx.values[10:20, 10:20] = 55
    cog_path = _write_cog(tmp_path / "cached.tif", xx, compress=None)

    drv = AsyncGeoTiffDriver(store_options={"retry_config": {"max_retries": 3}})
    env = drv.capture_env()
    assert env == {}

    load_state = drv.new_load(gbox, chunks={"x": 64, "y": 64})
    with drv.restore_env(env, load_state) as ctx:
        rdr = drv.open(RasterSource(cog_path.as_uri()), ctx)

    # Pickle round-trips
    drv2 = pickle.loads(pickle.dumps(drv))
    assert isinstance(drv2, AsyncGeoTiffDriver)
    ls2 = pickle.loads(pickle.dumps(load_state))
    assert isinstance(ls2, LoadContext)
    assert ls2.store_options == {"retry_config": {"max_retries": 3}}
    rdr2 = pickle.loads(pickle.dumps(rdr))
    assert isinstance(rdr2, AsyncGeoTiffReader)
    env2 = pickle.loads(pickle.dumps(env))
    assert env2 == env

    # Header cache hit test
    clear_caches()
    assert len(_GEOTIFF_CACHE) == 0
    cfg = RasterLoadParams()
    src = RasterSource(cog_path.as_uri())

    with patch.object(
        async_geotiff.GeoTIFF, "open", wraps=async_geotiff.GeoTIFF.open
    ) as spy_open:
        async_geotiff_read(src, cfg, gbox[:64, :64])
        async_geotiff_read(src, cfg, gbox[64:, 64:])
        assert spy_open.call_count == 1
        assert len(_GEOTIFF_CACHE) == 1

        clear_caches()
        assert len(_GEOTIFF_CACHE) == 0
        async_geotiff_read(src, cfg, gbox[:64, :64])
        assert spy_open.call_count == 2
