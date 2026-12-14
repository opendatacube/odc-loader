# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
"""async-geotiff / obstore reader driver."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Coroutine, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar
from urllib.parse import unquote, urlparse

import async_geotiff.exceptions
import numpy as np
import obstore.exceptions
import obstore.store
import rasterio.errors
import rasterio.warp
from async_geotiff import GeoTIFF, Overview, Store, Window
from odc.geo.geobox import GeoBox
from odc.geo.overlap import compute_reproject_roi
from odc.geo.roi import roi_is_empty, roi_shape
from odc.geo.warp import resampling_s2rio

from ._reader import (
    nodata_mask,
    pick_overview,
    resolve_band_query,
    resolve_dst_dtype,
    resolve_dst_nodata,
    resolve_src_nodata,
    same_nodata,
)
from .types import (
    AuxReader,
    DaskRasterReader,
    MDParser,
    RasterLoadParams,
    RasterSource,
    ReaderSubsetSelection,
)

log = logging.getLogger(__name__)
T = TypeVar("T")

_HEADER_CACHE_SIZE = 128
_HALO_MODES = frozenset({"cubic", "cubic_spline", "lanczos", "average", "gauss"})

_LOCK = threading.Lock()
_LOOP: asyncio.AbstractEventLoop | None = None
_LOOP_THREAD: threading.Thread | None = None
_LOOP_PID: int | None = None
_CACHE_PID: int | None = None
_STORE_CACHE: dict[tuple[str, Any], Any] = {}
_GEOTIFF_CACHE: OrderedDict[tuple[Any, str], GeoTIFF] = OrderedDict()


def _ensure_loop() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    global _LOOP, _LOOP_THREAD, _LOOP_PID
    pid = os.getpid()
    with _LOCK:
        if (
            _LOOP_PID == pid
            and _LOOP is not None
            and _LOOP_THREAD is not None
            and _LOOP_THREAD.is_alive()
            and _LOOP.is_running()
            and not _LOOP.is_closed()
        ):
            return _LOOP, _LOOP_THREAD

        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _run() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(ready.set)
            loop.run_forever()

        thread = threading.Thread(
            target=_run, daemon=True, name="odc-async-geotiff-loop"
        )
        thread.start()
        ready.wait()
        _LOOP, _LOOP_THREAD, _LOOP_PID = loop, thread, pid
        return loop, thread


def run_on_loop(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` on the shared fork-safe background event loop."""
    loop, thread = _ensure_loop()
    if thread.ident == threading.get_ident():
        coro.close()
        raise RuntimeError("Cannot call sync bridge from the background event loop.")
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


def _reset_caches_on_fork() -> None:
    global _CACHE_PID
    if _CACHE_PID != (pid := os.getpid()):
        _STORE_CACHE.clear()
        _GEOTIFF_CACHE.clear()
        _CACHE_PID = pid


def clear_caches() -> None:
    """Clear worker-local obstore and GeoTIFF header caches."""
    with _LOCK:
        _STORE_CACHE.clear()
        _GEOTIFF_CACHE.clear()


def _freeze(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return tuple((k, _freeze(v)) for k, v in sorted(obj.items()))
    hash(obj)  # raises TypeError if unhashable
    return obj


def resolve_store(
    uri: str,
    *,
    store: Store | None = None,
    store_options: Mapping[str, Any] | None = None,
    path_from_href: Callable[[str], str] | None = None,
) -> tuple[Any, str]:
    """Resolve a URI or local path into ``(store, object_path)``."""
    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()
    is_local = scheme == "" or (len(scheme) == 1 and os.name == "nt")

    if path_from_href is not None:
        path = path_from_href(uri)
    elif is_local:
        path = os.path.abspath(uri).lstrip("/")
    elif scheme == "file":
        path = unquote(parsed.path).lstrip("/")
    else:
        path = parsed.path.lstrip("/")

    if store is not None:
        return store, path

    root_url = (
        "file:///" if (is_local or scheme == "file") else f"{scheme}://{parsed.netloc}"
    )
    opts = dict(store_options) if store_options else {}
    try:
        key = (root_url, _freeze(opts))
    except TypeError:
        return obstore.store.from_url(root_url, **opts), path

    with _LOCK:
        _reset_caches_on_fork()
        if (cached := _STORE_CACHE.get(key)) is None:
            cached = obstore.store.from_url(root_url, **opts)
            _STORE_CACHE[key] = cached
        return cached, path


def _open_geotiff(
    uri: str,
    *,
    store: Store | None = None,
    store_options: Mapping[str, Any] | None = None,
    path_from_href: Callable[[str], str] | None = None,
) -> GeoTIFF:
    resolved_store, path = resolve_store(
        uri, store=store, store_options=store_options, path_from_href=path_from_href
    )
    key = (id(resolved_store), path)
    with _LOCK:
        _reset_caches_on_fork()
        if (cached := _GEOTIFF_CACHE.get(key)) is not None:
            _GEOTIFF_CACHE.move_to_end(key)
            return cached

    geotiff = run_on_loop(GeoTIFF.open(path, store=resolved_store))
    with _LOCK:
        _reset_caches_on_fork()
        _GEOTIFF_CACHE[key] = geotiff
        _GEOTIFF_CACHE.move_to_end(key)
        while len(_GEOTIFF_CACHE) > _HEADER_CACHE_SIZE:
            _GEOTIFF_CACHE.popitem(last=False)
    return geotiff


@dataclass(frozen=True)
class LoadContext:
    """Shared context for an ``AsyncGeoTiffDriver`` load."""

    store: Store | None = None
    store_options: dict[str, Any] = field(default_factory=dict)
    path_from_href: Callable[[str], str] | None = None


class AsyncGeoTiffReader:
    """Reader part of the async-geotiff driver."""

    # pylint: disable=too-few-public-methods

    def __init__(self, src: RasterSource, ctx: LoadContext) -> None:
        self._src = src
        self._ctx = ctx

    def read(
        self,
        cfg: RasterLoadParams,
        dst_geobox: GeoBox,
        *,
        dst: np.ndarray | None = None,
        selection: ReaderSubsetSelection | None = None,
    ) -> tuple[tuple[slice, slice], np.ndarray]:
        return async_geotiff_read(
            self._src,
            cfg,
            dst_geobox,
            dst=dst,
            selection=selection,
            store=self._ctx.store,
            store_options=self._ctx.store_options,
            path_from_href=self._ctx.path_from_href,
        )


class AsyncGeoTiffDriver:
    """ReaderDriver using ``async-geotiff`` + ``obstore`` for I/O and rasterio for warps."""

    def __init__(
        self,
        *,
        store: Store | None = None,
        store_options: Mapping[str, Any] | None = None,
        path_from_href: Callable[[str], str] | None = None,
        md_parser: MDParser | None = None,
        aux_reader: AuxReader | None = None,
        dask_reader: DaskRasterReader | None = None,
    ) -> None:
        self._ctx = LoadContext(
            store=store,
            store_options=dict(store_options) if store_options else {},
            path_from_href=path_from_href,
        )
        self._md_parser = md_parser
        self._aux_reader = aux_reader
        self._dask_reader = dask_reader

    def new_load(
        self, geobox: GeoBox, *, chunks: dict[str, int] | None = None
    ) -> LoadContext:
        return self._ctx

    def finalise_load(self, load_state: LoadContext) -> Any:
        return None

    def capture_env(self) -> dict[str, Any]:
        return {}

    @contextmanager
    def restore_env(
        self, env: dict[str, Any], load_state: LoadContext
    ) -> Iterator[LoadContext]:
        yield load_state

    def open(self, src: RasterSource, ctx: LoadContext) -> AsyncGeoTiffReader:
        return AsyncGeoTiffReader(src, ctx)

    @property
    def md_parser(self) -> MDParser | None:
        return self._md_parser

    @property
    def dask_reader(self) -> DaskRasterReader | None:
        return self._dask_reader

    @property
    def aux_reader(self) -> AuxReader | None:
        return self._aux_reader


def _clamp_and_pad_roi(
    roi: tuple[slice, slice], height: int, width: int, pad: int = 0
) -> tuple[slice, slice]:
    if roi_is_empty(roi):
        return roi
    rs, cs = roi
    r0, r1 = max(0, rs.start - pad), min(height, rs.stop + pad)
    c0, c1 = max(0, cs.start - pad), min(width, cs.stop + pad)
    return (
        (slice(r0, r1), slice(c0, c1))
        if r1 > r0 and c1 > c0
        else (slice(0, 0), slice(0, 0))
    )


def _is_io_error(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            obstore.exceptions.BaseError,
            async_geotiff.exceptions.WindowError,
            OSError,
            rasterio.errors.RasterioError,
        ),
    ) or type(exc).__module__.startswith("async_tiff")


def async_geotiff_read(
    src: RasterSource,
    cfg: RasterLoadParams,
    dst_geobox: GeoBox,
    dst: np.ndarray | None = None,
    selection: ReaderSubsetSelection | None = None,
    *,
    store: Store | None = None,
    store_options: Mapping[str, Any] | None = None,
    path_from_href: Callable[[str], str] | None = None,
) -> tuple[tuple[slice, slice], np.ndarray]:
    """Read part of a COG via ``async-geotiff`` overlapping ``dst_geobox``."""
    if src.subdataset is not None:
        raise NotImplementedError("async-geotiff driver does not support subdatasets")

    ydim = src.ydim
    dst_byx = (
        dst.transpose([2, 0, 1])
        if dst is not None and dst.ndim == 3 and ydim == 0
        else dst
    )

    try:
        roi, out = _read(
            src,
            cfg,
            dst_geobox,
            dst_byx,
            selection=selection,
            store=store,
            store_options=store_options,
            path_from_href=path_from_href,
        )
    except Exception as e:
        if not _is_io_error(e):
            raise
        if cfg.fail_on_error:
            log.error("Failed to load %s:%d: '%s'", src.uri, src.band, e)
            raise
        log.warning("Ignoring read failure for %s:%d: '%s'", src.uri, src.band, e)
        out = dst[0:0, 0:0] if dst is not None else np.ndarray((0, 0), dtype=cfg.dtype)
        return np.s_[0:0, 0:0], out

    if out.ndim == 2 or ydim == 1:
        return roi, out
    return roi, dst[roi] if dst is not None else out.transpose([1, 2, 0])


def _read(
    src: RasterSource,
    cfg: RasterLoadParams,
    dst_geobox: GeoBox,
    dst: np.ndarray | None = None,
    selection: ReaderSubsetSelection | None = None,
    *,
    store: Store | None = None,
    store_options: Mapping[str, Any] | None = None,
    path_from_href: Callable[[str], str] | None = None,
) -> tuple[tuple[slice, slice], np.ndarray]:
    # pylint: disable=too-many-locals
    ttol = 0.9 if cfg.nearest else 0.05
    gt = _open_geotiff(
        src.uri, store=store, store_options=store_options, path_from_href=path_from_href
    )

    bidx = resolve_band_query(src, gt.count, selection=selection)
    src_gbox = GeoBox((gt.height, gt.width), gt.transform, gt.crs)
    rr = compute_reproject_roi(src_gbox, dst_geobox, ttol=ttol)

    reader: GeoTIFF | Overview = gt
    if cfg.use_overviews and rr.read_shrink > 1 and gt.overviews:
        base_scale = abs(gt.transform.a)
        factors = [
            max(
                1,
                round(abs(o.transform.a) / base_scale)
                if base_scale
                else round(gt.width / o.width),
            )
            for o in gt.overviews
        ]
        if (ovr_idx := pick_overview(rr.read_shrink, factors)) is not None:
            reader = gt.overviews[ovr_idx]
            rr = compute_reproject_roi(
                GeoBox((reader.height, reader.width), reader.transform, gt.crs),
                dst_geobox,
                ttol=ttol,
            )

    roi_dst: tuple[slice, slice] = rr.roi_dst  # type: ignore[assignment]
    prefix = () if isinstance(bidx, int) else (len(bidx),)
    if dst is not None:
        _dst = dst[(...,) + roi_dst]
    else:
        dtype_str = str(gt.dtype) if gt.dtype is not None else "float32"
        dtype = resolve_dst_dtype(dtype_str, cfg)
        _dst = np.ndarray(prefix + roi_shape(roi_dst), dtype=dtype)

    src_nodata = resolve_src_nodata(gt.nodata, cfg)
    dst_nodata = resolve_dst_nodata(_dst.dtype, cfg, src_nodata)
    is_paste = rr.paste_ok and rr.read_shrink == 1
    pad = 2 if (not is_paste and cfg.resampling in _HALO_MODES) else 0
    roi_src = _clamp_and_pad_roi(
        rr.roi_src,  # type: ignore[arg-type]
        reader.height,
        reader.width,
        pad=pad,
    )

    if roi_is_empty(roi_dst) or roi_is_empty(roi_src):
        if not roi_is_empty(roi_dst) and dst_nodata is not None:
            np.copyto(_dst, dst_nodata)
        return (roi_dst, _dst)

    rs, cs = roi_src
    raster = run_on_loop(
        reader.read(
            window=Window(
                int(cs.start),
                int(rs.start),
                int(cs.stop - cs.start),
                int(rs.stop - rs.start),
            )
        )
    )
    data = np.asarray(raster.data)
    src_pix = data[bidx - 1] if isinstance(bidx, int) else data[[b - 1 for b in bidx]]

    if is_paste:
        np.copyto(_dst, src_pix)
        if dst_nodata is not None and not same_nodata(src_nodata, dst_nodata):
            np.copyto(_dst, dst_nodata, where=nodata_mask(src_pix, src_nodata))
    else:
        rasterio.warp.reproject(
            source=src_pix,
            destination=_dst,
            src_transform=raster.transform,
            src_crs=str(gt.crs),
            src_nodata=src_nodata,
            dst_transform=dst_geobox[roi_dst].transform,
            dst_crs=str(dst_geobox.crs),
            dst_nodata=dst_nodata,
            resampling=resampling_s2rio(cfg.resampling),
        )
    return (roi_dst, _dst)
