"""3D medical volumes: readers, a prep (spacing, dtype), chunked encoding and the ``volume-chunks`` codec.

    vol = load_volume("scan.nii.gz")                         # VolumeData(array, spacing, affine); DICOM dirs too
    vol = VolumePrep.prepare(vol, spacing=(1.5, 1.5, 1.5), dtype="int16")
    blobs, meta = encode_volume(vol.array, chunk=(64, 64, 64), compression="zstd")
    units = VolumeChunks(("image", "mask")).cover(meta, record, boxes)       # only the chunks a crop touches

A volume is ``(D, H, W)`` or ``(C, D, H, W)``. It is cut into a row-major grid of chunks ``(C, cd, ch, cw)`` (edge
chunks are cut, not padded), each compressed on its own (zstd, lz4, zlib or none), so a crop reads and decompresses
only the chunks it overlaps. :func:`stable_datasets.codecs.chunks.chunk_boxes` (also imported here) is that grid.
Aligned arrays of one record (an image and its mask) share a grid: unit ``a * n + c``
is chunk ``c`` of array ``a`` of ``n`` chunks, so one plan reads both. ``nibabel`` (NIfTI) and ``pydicom`` (DICOM) are
optional; ``nvcomp`` optionally decompresses chunks on the GPU (``VolumeChunks(gpu=True)``), else the CPU does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.fallbacks import warn_once
from .base import Units, cover_grid_or_regions, grid_cover, ragged_unit_ranges
from .chunks import COMPRESSIONS, _compressor, _decompressor, chunk_boxes, decompressor
from .prepare import Prep


@dataclass
class VolumeData:
    """A volume as read from a file: ``array`` (D, H, W) or (C, D, H, W), voxel ``spacing`` (mm along D, H, W) and the
    4x4 voxel-to-world ``affine``; spacing and affine are None when the source has none."""

    array: np.ndarray
    spacing: tuple[float, float, float] | None = None
    affine: np.ndarray | None = field(default=None, repr=False)


# -- readers ------------------------------------------------------------------------------------------------------


def _need(module: str, what: str, extra: str = "volumes"):
    try:
        return __import__(module)
    except ImportError as e:
        raise ImportError(
            f"reading {what} needs the {module} package (pip install {module}, or pip install stable-datasets[{extra}])"
        ) from e


def read_nifti(path) -> VolumeData:
    """A NIfTI file (``.nii`` / ``.nii.gz``) with its array axes kept as stored; a 4th axis becomes the channel axis."""
    nib = _need("nibabel", "NIfTI files (.nii, .nii.gz)")
    img = nib.load(str(path))
    array = np.asanyarray(img.dataobj)
    if array.ndim == 4:
        array = np.moveaxis(array, -1, 0)
    elif array.ndim != 3:
        raise ValueError(f"{path}: a volume has 3 or 4 axes, the file has {array.ndim}")
    return VolumeData(np.ascontiguousarray(array), tuple(float(z) for z in img.header.get_zooms()[:3]), img.affine)


def read_dicom(path) -> VolumeData:
    """A DICOM series: a directory of slices (or one multi-frame file), stacked along the slice position, with the
    rescale slope and intercept applied (kept integer when they are)."""
    pydicom = _need("pydicom", "DICOM files")
    path = Path(path)
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    slices = []
    for f in files:
        try:
            slices.append(pydicom.dcmread(str(f), force=False))
        except Exception:  # not a DICOM file (README, index): skip it
            continue
    slices = [s for s in slices if "PixelData" in s]
    if not slices:
        raise ValueError(f"{path}: no DICOM slices with pixel data")
    if len(slices) == 1 and int(getattr(slices[0], "NumberOfFrames", 1)) > 1:
        one, frames = slices[0], slices[0].pixel_array
        positions = np.arange(len(frames), dtype=np.float64)
        stack = [frames[i] for i in range(len(frames))]
        meta = [one] * len(frames)
    else:
        normal = np.array([0.0, 0.0, 1.0])
        first = slices[0]
        if hasattr(first, "ImageOrientationPatient"):
            iop = np.array(first.ImageOrientationPatient, np.float64)
            normal = np.cross(iop[:3], iop[3:])

        def position(s) -> float:
            if hasattr(s, "ImagePositionPatient"):
                return float(np.dot(np.array(s.ImagePositionPatient, np.float64), normal))
            return float(getattr(s, "InstanceNumber", 0))

        slices.sort(key=position)
        positions = np.array([position(s) for s in slices])
        stack, meta = [s.pixel_array for s in slices], slices
    scaled = []
    for pix, s in zip(stack, meta):
        slope, intercept = float(getattr(s, "RescaleSlope", 1)), float(getattr(s, "RescaleIntercept", 0))
        if slope == 1 and intercept == 0:
            scaled.append(pix)
        elif slope == int(slope) and intercept == int(intercept):
            scaled.append(pix.astype(np.int32) * int(slope) + int(intercept))
        else:
            scaled.append(pix.astype(np.float32) * slope + intercept)
    array = np.stack(scaled)
    first = meta[0]
    row, col = (float(v) for v in getattr(first, "PixelSpacing", (1.0, 1.0)))
    step = float(np.median(np.abs(np.diff(positions)))) if len(positions) > 1 else float(
        getattr(first, "SliceThickness", 1.0))  # fmt: skip
    affine = np.eye(4)
    if hasattr(first, "ImageOrientationPatient") and hasattr(first, "ImagePositionPatient"):
        iop = np.array(first.ImageOrientationPatient, np.float64)
        affine[:3, 0], affine[:3, 1] = iop[:3] * col, iop[3:] * row
        affine[:3, 2] = np.cross(iop[:3], iop[3:]) * step
        affine[:3, 3] = np.array(first.ImagePositionPatient, np.float64)
    return VolumeData(np.ascontiguousarray(array), (step, row, col), affine)


def load_volume(value: Any) -> VolumeData:
    """A :class:`VolumeData` from an array, tensor, ``{"array", "spacing", "affine"}`` dict, nibabel image, or the path
    of a NIfTI file, DICOM series (directory) or ``.npy`` file."""
    if isinstance(value, VolumeData):
        return value
    if isinstance(value, Mapping):
        array = load_volume(value["array"]).array
        spacing = value.get("spacing")
        affine = value.get("affine")
        return VolumeData(
            array,
            None if spacing is None else tuple(float(s) for s in spacing),
            None if affine is None else np.asarray(affine, np.float64),
        )
    if isinstance(value, str | Path):
        path = Path(value)
        name = path.name.lower()
        if name.endswith((".nii", ".nii.gz")):
            return read_nifti(path)
        if name.endswith(".npy"):
            return VolumeData(np.load(path))
        if path.is_dir() or name.endswith((".dcm", ".dicom")):
            return read_dicom(path)
        raise ValueError(f"{path}: not a NIfTI (.nii, .nii.gz), DICOM (.dcm or a directory) or .npy volume")
    if hasattr(value, "dataobj") and hasattr(value, "affine"):  # a nibabel image
        array = np.asanyarray(value.dataobj)
        array = np.moveaxis(array, -1, 0) if array.ndim == 4 else array
        return VolumeData(
            np.ascontiguousarray(array), tuple(float(z) for z in value.header.get_zooms()[:3]), value.affine
        )
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    return VolumeData(np.asarray(value))


# -- prep ---------------------------------------------------------------------------------------------------------


def resample(array: np.ndarray, spacing, target, *, order: int = 1) -> np.ndarray:
    """``array`` ((D, H, W) or (C, D, H, W)) resampled from voxel ``spacing`` to ``target`` (spline ``order``: 0 is
    nearest neighbour, for label maps)."""
    from scipy.ndimage import zoom

    factors = np.asarray(spacing, np.float64) / np.asarray(target, np.float64)
    if np.allclose(factors, 1.0):
        return array
    spatial = array.shape[-3:]
    out_shape = np.maximum(np.rint(np.asarray(spatial) * factors).astype(int), 1)
    exact = out_shape / np.asarray(spatial)
    lead = (1,) * (array.ndim - 3)
    out = zoom(array, lead + tuple(exact), order=order, mode="nearest", grid_mode=False)
    if order and array.dtype.kind in "iu":
        info = np.iinfo(array.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(array.dtype, copy=False)


@dataclass(frozen=True)
class VolumePrep(Prep):
    """spacing: target voxel spacing in mm along (D, H, W) (a number for all three); a volume with a different spacing
    is resampled, and one with no spacing is an error. dtype: the stored dtype. order: spline order of the resampling
    (0 for label maps, the default 1 for images). chunk, compression, level: how the volume is chunked and compressed
    when ``materialize`` writes it (None: the column's own)."""

    feature = "Volume"
    stored_format = "volume"

    spacing: tuple[float, float, float] | float | None = None
    dtype: str | None = None
    order: int = 1
    chunk: int | tuple[int, int, int] | None = None
    compression: str | None = None
    level: int | None = None

    def __post_init__(self):
        if self.spacing is not None:
            s = (float(self.spacing),) * 3 if isinstance(self.spacing, int | float) else tuple(
                float(v) for v in self.spacing)  # fmt: skip
            if len(s) != 3 or min(s) <= 0:
                raise ValueError(f"spacing needs three positive numbers (D, H, W), got {self.spacing!r}")
            object.__setattr__(self, "spacing", s)
        if self.dtype is not None:
            np.dtype(self.dtype)
        if self.order not in range(6):
            raise ValueError(f"order must be a spline order 0..5, got {self.order!r}")
        if self.chunk is not None:
            object.__setattr__(self, "chunk", chunk_shape(self.chunk))
        if self.compression is not None and self.compression not in COMPRESSIONS:
            raise ValueError(f"compression must be one of {COMPRESSIONS}, got {self.compression!r}")

    def __call__(self, raw) -> VolumeData:
        vol = load_volume(raw)
        array, spacing = vol.array, vol.spacing
        if self.spacing is not None and spacing is not None and not np.allclose(spacing, self.spacing):
            array = resample(array, spacing, self.spacing, order=self.order)
            spacing = self.spacing
        elif self.spacing is not None and spacing is None:
            raise ValueError(f"cannot resample to spacing={self.spacing}: the volume has no voxel spacing")
        if self.dtype is not None and array.dtype != np.dtype(self.dtype):
            array = _cast(array, np.dtype(self.dtype))
        return VolumeData(np.ascontiguousarray(array), spacing, vol.affine)

    def output_feature(self, feature):
        """``feature`` with this prep's chunking, compression, spacing and (image volumes) dtype."""
        settings = {"chunk": self.chunk, "compression": self.compression, "level": self.level, "spacing": self.spacing}
        if feature.kind != "label":
            settings["dtype"] = self.dtype
        settings = {k: v for k, v in settings.items() if v is not None}
        return feature.replace(**settings) if settings else feature


def _cast(array: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype.kind in "iu" and array.dtype.kind == "f":
        info = np.iinfo(dtype)
        return np.clip(np.rint(array), info.min, info.max).astype(dtype)
    return array.astype(dtype)


# -- chunked encoding ---------------------------------------------------------------------------------------------


def chunk_shape(chunk, ndim: int = 3) -> tuple[int, ...]:
    c = (int(chunk),) * ndim if isinstance(chunk, int | np.integer) else tuple(int(v) for v in chunk)
    if len(c) != ndim or min(c) < 1:
        raise ValueError(f"chunk must be a positive int or {ndim} positive ints, got {chunk!r}")
    return c


def encode_volume(array: np.ndarray, chunk, compression: str = "zstd", level: int | None = None):
    """A ``(D, H, W)`` or ``(C, D, H, W)`` array as compressed chunks: (list of bytes in chunk order, meta)."""
    array = np.ascontiguousarray(array)
    if array.ndim not in (3, 4):
        raise ValueError(f"a volume has 3 or 4 axes, got shape {array.shape}")
    if compression not in COMPRESSIONS:
        raise ValueError(f"compression must be one of {COMPRESSIONS}, got {compression!r}")
    x = array if array.ndim == 4 else array[None]
    shape, cs = np.asarray(x.shape[1:], np.int64), chunk_shape(chunk)
    compress = _compressor(compression, level)
    blobs = []
    for box in chunk_boxes(shape, cs):
        lo, hi = box[:3], box[3:]
        blobs.append(compress(np.ascontiguousarray(x[:, lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]).tobytes()))
    return blobs, {"shape": tuple(int(s) for s in shape), "chunk": cs, "channels": int(x.shape[0]),
                   "dtype": array.dtype.str, "compression": compression}  # fmt: skip


def foreground_points(labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(classes, counts, coords)`` of a label volume: its non-zero classes, each class's voxel count, and for every
    class ``min(count, k)`` of its voxel coordinates (D, H, W), evenly spaced in raster order, class after class."""
    labels = np.asarray(labels).reshape(labels.shape[-3:])
    classes = np.unique(labels)
    classes = classes[classes != 0].astype(np.int32)
    counts, coords = [], []
    for c in classes:
        flat = np.flatnonzero(labels == c)
        counts.append(len(flat))
        keep = flat[(np.arange(min(len(flat), k)) * len(flat)) // min(len(flat), k)]
        coords.append(np.stack(np.unravel_index(keep, labels.shape), 1).astype(np.int32))
    return classes, np.asarray(counts, np.int64), np.concatenate(coords) if coords else np.zeros((0, 3), np.int32)


def num_chunks(shape, chunk) -> int:
    return int(np.prod(-(-np.asarray(shape, np.int64) // np.asarray(chunk, np.int64))))


def decode_region(chunks: Mapping[int, bytes], meta: Mapping, box, *, allow_missing: bool = False,
                  decompress=None) -> np.ndarray:  # fmt: skip
    """The region ``box`` (starts then stops, in D, H, W) of a volume as a ``(C, d, h, w)`` array, from the chunks it
    covers (chunk id -> compressed bytes). ``meta``: shape, chunk, channels, dtype, compression."""
    shape, cs = np.asarray(meta["shape"], np.int64), np.asarray(meta["chunk"], np.int64)
    channels, dtype = int(meta["channels"]), np.dtype(meta["dtype"])
    box = np.asarray(box, np.int64)
    lo, hi = np.clip(box[:3], 0, shape), np.clip(box[3:], 0, shape)
    out = np.zeros((channels, *np.maximum(hi - lo, 0)), dtype)
    if (hi <= lo).any():
        return out
    decompress = decompress or _decompressor(meta["compression"])
    every = chunk_boxes(shape, cs)
    for cid in grid_cover(shape[None], cs[None], np.concatenate([lo, hi])[None]).ids:
        c = every[cid]
        if int(cid) not in chunks:
            if allow_missing:
                continue
            raise KeyError(f"chunk {cid} of the region is missing")
        data = np.frombuffer(decompress(chunks[int(cid)]), dtype).reshape((channels, *(c[3:] - c[:3])))
        a, b = np.maximum(c[:3], lo), np.minimum(c[3:], hi)
        out[(slice(None), *(slice(x - s, y - s) for x, y, s in zip(a, b, lo)))] = data[
            (slice(None), *(slice(x - s, y - s) for x, y, s in zip(a, b, c[:3])))
        ]
    return out


# -- the codec ----------------------------------------------------------------------------------------------------


# nvcomp's RAW LZ4 reads the LZ4 block format; the store's lz4 chunks are lz4 frames, so only zstd frames are decoded
# on the GPU.
_NVCOMP_ALGORITHMS = {"zstd": "Zstd"}
NVCOMP_ALGORITHMS = _NVCOMP_ALGORITHMS


def nvcomp_available() -> bool:
    """True when NVIDIA's ``nvcomp`` Python package can decompress on a CUDA device."""
    try:
        import torch
        from nvidia import nvcomp  # noqa: F401
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


_codecs: dict = {}


def nvcomp_codec(algorithm: str, stream: int | None = None):
    """``(nvcomp module, Codec)`` for plain ``algorithm`` frames on ``stream`` (a ``cudaStream_t`` integer; default: nvcomp's
    own). The chunks are bare frames, not nvcomp's native container, so the codec reads the RAW bitstream kind (nvcomp
    5.x and 6.x both default to ``NVCOMP_NATIVE`` and refuse them)."""
    from nvidia import nvcomp

    key = (id(nvcomp), algorithm, stream)
    hit = _codecs.get(key)
    if hit is None:
        kw: dict = {}
        raw = getattr(getattr(nvcomp, "BitstreamKind", None), "RAW", None)
        if raw is not None:
            kw["bitstream_kind"] = raw
        if stream is not None:
            kw["cuda_stream"] = int(stream)
        if len(_codecs) >= 8:
            _codecs.pop(next(iter(_codecs)))
        hit = _codecs[key] = (nvcomp, nvcomp.Codec(algorithm=algorithm, **kw))
    return hit


def nvcomp_alignment(algorithm: str, stream: int | None = None) -> int:
    """The byte alignment nvcomp needs of every compressed chunk and every output buffer (1 when it does not say)."""
    _, codec = nvcomp_codec(algorithm, stream)
    getter = getattr(codec, "get_required_decompression_alignment", None)
    return max(1, int(getter())) if getter is not None else 1


def nvcomp_decode_into(
    algorithm: str, src, src_off, src_len, dst, dst_off, dst_len, stream: int | None = None
) -> None:
    """Decompress the chunks ``src[src_off[i] : src_off[i] + src_len[i]]`` of one device ``uint8`` tensor into the slots
    ``dst[dst_off[i] : dst_off[i] + dst_len[i]]`` of another, in one nvcomp call. nvcomp 6.x takes and gives a
    ``BatchArray`` (here ``as_arrays`` carves both tensors); 5.x takes lists of ``Array``."""
    nvcomp, codec = nvcomp_codec(algorithm, stream)
    src_off, src_len = [int(v) for v in src_off], [int(v) for v in src_len]
    dst_off, dst_len = [int(v) for v in dst_off], [int(v) for v in dst_len]
    kw = {} if stream is None else {"cuda_stream": int(stream)}
    if hasattr(nvcomp, "BatchArray"):
        codec.decode(nvcomp.as_arrays(src, src_off, src_len, **kw), out=nvcomp.as_arrays(dst, dst_off, dst_len, **kw))
    else:
        codec.decode(
            [nvcomp.as_array(src[o : o + n], **kw) for o, n in zip(src_off, src_len)],
            out=[nvcomp.as_array(dst[o : o + n], **kw) for o, n in zip(dst_off, dst_len)],
        )


def nvcomp_decode(algorithm: str, tensors) -> list:
    """Each device ``uint8`` tensor of ``tensors`` decompressed, as device ``uint8`` tensors (nvcomp 5.x lists or 6.x
    ``BatchArray``)."""
    import torch

    nvcomp, codec = nvcomp_codec(algorithm)
    if hasattr(nvcomp, "BatchArray"):
        decoded = codec.decode(nvcomp.as_arrays(list(tensors)))
    else:
        decoded = codec.decode([nvcomp.as_array(t) for t in tensors])
    return [torch.as_tensor(decoded[i]).reshape(-1).view(torch.uint8) for i in range(len(tensors))]


def _gpu_decompress(blobs: Sequence[bytes], compression: str) -> list[bytes] | None:
    """The chunks decompressed together on the GPU by nvcomp, or None (use the CPU) when nvcomp cannot."""
    algorithm = _NVCOMP_ALGORITHMS.get(compression)
    if algorithm is None or not nvcomp_available():
        warn_once(
            "nvcomp:unavailable",
            "VolumeChunks(gpu=True) needs the nvcomp package, CUDA and zstd chunks: decompressing on the CPU",
            fix="pip install nvidia-nvcomp-cu12 on a CUDA node (or pass gpu=False to silence this)",
            stacklevel=3,
        )
        return None
    try:
        import torch

        decoded = nvcomp_decode(algorithm, [torch.frombuffer(bytearray(b), dtype=torch.uint8).cuda() for b in blobs])
        return [d.cpu().numpy().tobytes() for d in decoded]
    except Exception as e:  # a failed GPU decode is never a failed batch: the CPU decodes it
        warn_once(
            "nvcomp:failed",
            f"nvcomp could not decompress the chunks ({e!r}): decompressing on the CPU",
            fix="check the nvcomp / CUDA install (pip install -U nvidia-nvcomp-cu12), or pass gpu=False",
        )
        return None


class VolumeChunks:
    """The ``volume-chunks`` codec: each record is the compressed chunks of ``arrays`` (names, e.g. ``("image",
    "mask")``) back to back, array by array; every array of a record has one shape and chunk grid. A box decodes to
    ``{name: (C, d, h, w) array}``. ``gpu=True`` decompresses on the GPU with nvcomp when it can (main process
    only), else on the CPU."""

    name = "volume-chunks"
    channels_last = False

    def __init__(self, arrays: Sequence[str] = ("image",), *, gpu: bool = False):
        self.arrays = tuple(arrays)
        self.gpu = bool(gpu)

    def __repr__(self) -> str:
        return f"VolumeChunks({self.arrays!r}, gpu={self.gpu})"

    @staticmethod
    def prepare(raw, **opts) -> VolumeData:
        """``raw`` (an array, a NIfTI or DICOM path, ...) as a :class:`VolumeData` resampled to ``spacing`` and cast to
        ``dtype`` (see :class:`VolumePrep`)."""
        return VolumePrep.prepare(raw, **opts)

    @staticmethod
    def shapes(meta, record) -> np.ndarray:
        return np.asarray(meta["shape"], np.int64)[np.asarray(record, np.int64)]

    def n_chunks(self, meta, record) -> np.ndarray:
        shape = np.asarray(meta["shape"], np.int64)[np.asarray(record, np.int64)]
        chunk = np.asarray(meta["chunk"], np.int64)[np.asarray(record, np.int64)]
        return np.prod(-(-shape // chunk), axis=1)

    def cover(self, meta, record, boxes) -> Units:
        """Units (array-major chunk ids) of ``record`` that a box (starts then stops) or multi-box ``Regions`` of the
        shared grid overlaps, in every array."""
        record = np.asarray(record, np.int64)
        one = cover_grid_or_regions(np.asarray(meta["shape"])[record], np.asarray(meta["chunk"])[record], boxes)
        if len(self.arrays) == 1:
            return one
        n = self.n_chunks(meta, record)
        return Units.from_lists(
            [np.concatenate([one.of(i) + a * n[i] for a in range(len(self.arrays))]) for i in range(len(one))]
        )

    @staticmethod
    def header_size(meta, record) -> np.ndarray:
        return np.zeros(len(np.atleast_1d(record)), np.int64)

    @staticmethod
    def unit_ranges(meta, ragged, ragged_off, record, units: Units) -> tuple[np.ndarray, np.ndarray]:
        """Byte ranges inside each record's blob of the chunks ``units`` names (``ragged``: every record's chunk
        sizes, array by array)."""
        return ragged_unit_ranges(ragged, ragged_off, record, units)

    def decode_units(self, header, pieces, ids, meta_row, box) -> dict[str, np.ndarray]:
        n = num_chunks(meta_row["shape"], meta_row["chunk"])
        ids = np.asarray(ids, np.int64)
        out = {}
        for a, name in enumerate(self.arrays):
            mine = np.flatnonzero((ids >= a * n) & (ids < (a + 1) * n))
            blobs = [bytes(pieces[j]) for j in mine]
            local = [int(ids[j]) - a * n for j in mine]
            spec = meta_row["arrays"][a]
            meta = {**{k: meta_row[k] for k in ("shape", "chunk")}, **spec}
            fast = _gpu_decompress(blobs, spec["compression"]) if self.gpu and blobs else None
            if fast is not None:
                chunks = dict(zip(local, fast))
                meta = {**meta, "compression": "none"}
            else:
                chunks = dict(zip(local, blobs))
            out[name] = decode_region(chunks, meta, box, allow_missing=True)
        return out


__all__ = ["decompressor"]
