"""Composable transform combinators: ``Compose`` (``Chain``), ``MultiView``, ``RandomApply``, ``RandomChoice``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._paths import extract_sample_params, get_path, has_path, set_path, spatial_shape_of
from .ops import ColorJitter, Flip, Op, PatchMask, _UnmarkedCallable
from .regions import Regions


def _sparse_contrast_mask(
    ops: Sequence[Any],
    params: Sequence[Any],
    op_idx: int,
    stream_key: str | None,
    spatial_hw: tuple[int, int],
    *,
    device: Any,
    sample_idx: int | None = None,
):
    """Build a boolean pixel mask of downstream kept ``PatchMask`` patches for ``ColorJitter(contrast_pivot='view')``."""
    op = ops[op_idx]
    if not isinstance(op, ColorJitter) or op.contrast == 0.0 or op.contrast_pivot != "view":
        return None
    cur_key = stream_key
    flips_after: list[tuple[Flip, dict[str, Any]]] = []
    pm_op: PatchMask | None = None
    pm_params: dict[str, Any] | None = None
    for j in range(op_idx + 1, len(ops)):
        nxt = ops[j]
        if cur_key is not None and hasattr(nxt, "sources") and cur_key not in nxt.sources:
            continue
        if isinstance(nxt, PatchMask):
            pm_op = nxt
            pm_params = params[j]
            break
        if isinstance(nxt, Flip):
            flips_after.append((nxt, params[j]))
            if cur_key is not None:
                k_pos = nxt.sources.index(cur_key)
                cur_key = nxt.targets[k_pos]
            continue
        if getattr(nxt, "pointwise", False):
            if cur_key is not None and hasattr(nxt, "targets"):
                k_pos = nxt.sources.index(cur_key)
                cur_key = nxt.targets[k_pos]
            continue
        return None
    if pm_op is None or pm_params is None:
        return None

    import torch

    h, w = int(spatial_hw[0]), int(spatial_hw[1])
    ph, pw = pm_op._patch_hw()
    if h % ph != 0 or w % pw != 0:
        return None
    gh, gw = h // ph, w // pw
    patch_idx = pm_params["patch_idx"]
    if sample_idx is not None:
        idx_t = torch.as_tensor(patch_idx[sample_idx], dtype=torch.long, device=device)
        grid = torch.zeros(gh * gw, dtype=torch.bool, device=device)
        grid[idx_t] = True
        mask = grid.view(gh, 1, gw, 1).expand(gh, ph, gw, pw).reshape(h, w)
        for fl, fp in reversed(flips_after):
            if fp["flip"][sample_idx]:
                mask = mask.flip(fl.axis % 2)
        return mask

    b = len(patch_idx)
    idx_t = torch.as_tensor(patch_idx, dtype=torch.long, device=device)
    grid = torch.zeros((b, gh * gw), dtype=torch.bool, device=device)
    grid.scatter_(1, idx_t, True)
    mask = grid.view(b, gh, 1, gw, 1).expand(b, gh, ph, gw, pw).reshape(b, 1, h, w)
    for fl, fp in reversed(flips_after):
        flips = fp["flip"]
        if np.any(flips):
            ax = -1 if (fl.axis % 2) == 1 else -2
            if np.all(flips):
                mask = mask.flip(ax)
            else:
                m_f = torch.as_tensor(flips, dtype=torch.bool, device=device).view(b, 1, 1, 1)
                mask = torch.where(m_f, mask.flip(ax), mask)
    return mask


def _coerce_op(op: Any) -> Any:
    """Turn ``op`` into a native node: external callables are lowered by the translator registry when recognized
    (zero fusion break); any other callable runs as-is inside an ``_UnmarkedCallable``."""
    if isinstance(op, (Op, Compose, MultiView, RandomApply, RandomChoice)):
        return op
    if callable(op):
        from .translate import translate_callable

        res = translate_callable(op)
        if res.node is None:
            return _UnmarkedCallable(op, external=res.origin if res.matched else None, untranslated_reason=res.reason)
        node = res.node
        if not isinstance(node, (Op, Compose, MultiView, RandomApply, RandomChoice)):
            node = _UnmarkedCallable(node)
        object.__setattr__(node, "translated_from", res.origin)
        return node
    raise TypeError(f"Expected an Op, combinator, or callable, got {type(op).__name__}")


def _enable_compile_custom_ops(node: Any) -> None:
    """Opt every plain-callable wrapper inside ``node`` into ``torch.compile`` / ``jax.jit``."""
    if isinstance(node, _UnmarkedCallable):
        node.compile_custom_ops = True
    elif isinstance(node, Compose):
        for sub in node.ops:
            _enable_compile_custom_ops(sub)
    elif isinstance(node, MultiView):
        for br in node.branches:
            _enable_compile_custom_ops(br)
    elif isinstance(node, RandomApply):
        _enable_compile_custom_ops(node.op)
    elif isinstance(node, RandomChoice):
        for sub in node.ops:
            _enable_compile_custom_ops(sub)


def _check_fusion_breaks_once(node: Any) -> None:
    from .explain import check_fusion_breaks_once

    check_fusion_breaks_once(node)


def _node_preserves_origin(node: Any) -> bool:
    if isinstance(node, Compose):
        return all(_node_preserves_origin(sub) for sub in node.ops)
    if isinstance(node, RandomApply):
        return _node_preserves_origin(node.op)
    if isinstance(node, RandomChoice):
        return all(_node_preserves_origin(sub) for sub in node.ops)
    return bool(getattr(node, "preserves_origin", False) or getattr(node, "pointwise", False))


def _extract_params_tree(op: Any, params: Any, i: int) -> Any:
    if isinstance(op, Compose):
        return [_extract_params_tree(sub, p, i) for sub, p in zip(op.ops, params)]
    if isinstance(op, MultiView):
        if op.is_named:
            return {
                name: _extract_params_tree(br, bp, i)
                for name, br, bp in zip(op.names, op.branches, params["branches"])
            }
        return [_extract_params_tree(br, bp, i) for br, bp in zip(op.branches, params["branches"])]
    if isinstance(op, RandomApply):
        applied = bool(params["apply"][i])
        return {
            "op": "RandomApply",
            "apply": applied,
            "inner": _extract_params_tree(op.op, params["inner"], i) if applied else None,
        }
    if isinstance(op, RandomChoice):
        k = int(params["choice"][i])
        return {
            "op": "RandomChoice",
            "choice": k,
            "inner": _extract_params_tree(op.ops[k], params["inner"][k], i),
        }
    return extract_sample_params(type(op).__name__, params, i, op.sources, op.targets)


def _shapes_from_sample(transform: Any, sample: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Infer ``(1, ndim)`` spatial shapes for every external source key read by ``transform``."""
    ndim_by_key: dict[str, int] = {}

    def _visit(node: Any) -> None:
        if isinstance(node, Compose):
            for sub in node.ops:
                _visit(sub)
        elif isinstance(node, MultiView):
            for br in node.branches:
                _visit(br)
        elif isinstance(node, RandomApply):
            _visit(node.op)
        elif isinstance(node, RandomChoice):
            for sub in node.ops:
                _visit(sub)
        elif isinstance(node, Op):
            for src in node.sources:
                if src not in ndim_by_key and has_path(sample, src):
                    val = get_path(sample, src)
                    ndim_by_key[src] = node._spatial_ndim(val)

    _visit(transform)
    out: dict[str, np.ndarray] = {}
    for k, nd in ndim_by_key.items():
        out[k] = spatial_shape_of(get_path(sample, k), nd)
    return out


def _batch_size_of(batch: Mapping[str, Any]) -> int:
    for v in batch.values():
        if isinstance(v, Mapping):
            return _batch_size_of(v)
        if hasattr(v, "__len__"):
            return len(v)
    return 0


def _shapes_from_batch(transform: Any, batch: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Infer ``(B, ndim)`` spatial shapes for every external source key in a batched tensor dict."""
    ndim_by_key: dict[str, int] = {}

    def _visit(node: Any) -> None:
        if isinstance(node, Compose):
            for sub in node.ops:
                _visit(sub)
        elif isinstance(node, MultiView):
            for br in node.branches:
                _visit(br)
        elif isinstance(node, RandomApply):
            _visit(node.op)
        elif isinstance(node, RandomChoice):
            for sub in node.ops:
                _visit(sub)
        elif isinstance(node, Op):
            for src in node.sources:
                if src not in ndim_by_key and has_path(batch, src):
                    val = get_path(batch, src)
                    sample0 = val[0] if (hasattr(val, "__len__") and len(val) > 0) else val
                    ndim_by_key[src] = node._spatial_ndim(sample0)

    _visit(transform)
    out: dict[str, np.ndarray] = {}
    for k, nd in ndim_by_key.items():
        val = get_path(batch, k)
        b = len(val)
        if hasattr(val, "shape") and len(val.shape) > nd:
            sp = tuple(int(d) for d in val.shape[-nd:])
            out[k] = np.broadcast_to(np.array(sp, dtype=np.int64), (b, nd)).copy()
        elif isinstance(val, (list, tuple)) and b > 0:
            out[k] = np.concatenate([spatial_shape_of(v, nd) for v in val], axis=0)
        else:
            out[k] = np.ones((b, nd), dtype=np.int64)
    return out


def _is_batched_tensor_mapping(xs: Mapping[str, Any], sources: Sequence[str]) -> bool:
    """Return True when every present source value in ``xs`` is a batched tensor/array (not a ragged list)."""
    for s in sources:
        if has_path(xs, s):
            v = get_path(xs, s)
            if not (hasattr(v, "shape") and len(v.shape) >= 1):
                return False
    return True


def _stack_batch_outputs(items: list[Any]) -> Any:
    """Stack a list of per-sample outputs (tensors, dicts, or lists of dicts/tensors)."""
    if not items:
        return items
    first = items[0]
    if isinstance(first, Mapping):
        out: dict[str, Any] = {}
        for k in first:
            if k == "_params":
                out[k] = [it[k] for it in items]
            else:
                out[k] = _stack_batch_outputs([it[k] for it in items])
        return out
    if isinstance(first, list):
        return [_stack_batch_outputs([it[j] for it in items]) for j in range(len(first))]
    if hasattr(first, "shape") and hasattr(first, "device"):
        import torch

        if isinstance(first, torch.Tensor):
            return torch.stack(items, dim=0)
    if isinstance(first, np.ndarray):
        return np.stack(items, axis=0)
    return items


class Compose:
    """Sequential composition of ops and combinators (also aliased as ``Chain``).

    Supports both:

    - Dict-in / dict-out execution (``__call__(sample)``, ``apply(sample, params, i)``), with flat keys,
      dotted paths, list-valued shared keys, and optional ``record_params=True`` (writes ``_params``).
    - Raw tensor execution (``apply(tensor, params, i, origin=...)``) for ``Planner`` and reference tests.
    - Backward multi-box ``Regions`` propagation (handling ``Flip -> Crop``, ``Flip -> RRC``, and
      ``PatchMask`` sparse ``token_footprints``).

    Plain callables (including ``torchvision`` / ``torchaudio`` transforms) work directly as ops. Recognized external
    ops are lowered into native fused ops (see ``register_translator``); any other callable runs as-is per sample,
    breaks partial decode / GPU fusion, and emits a ``FusionBreakWarning`` once per pipeline.

    Args:
        record_params: write each sample's drawn parameters to ``_params``.
        warn_fusion_breaks: set ``False`` to silence ``FusionBreakWarning`` for this pipeline.
        compile_custom_ops: explicit opt-in (default ``False``, never silent) wrapping every unrecognized custom
            callable with ``torch.compile`` (torch tensors) or ``jax.jit`` (JAX arrays), cached per backend, with a
            warning plus eager fallback if compilation fails and eager execution for numpy / PIL inputs. Always
            bypassed when a loader runs with ``reference=True``.
    """

    def __init__(
        self,
        *ops: Any,
        record_params: bool = False,
        warn_fusion_breaks: bool = True,
        compile_custom_ops: bool = False,
    ):
        if len(ops) == 1 and isinstance(ops[0], (list, tuple)):
            raw = ops[0]
        else:
            raw = ops
        flat: list[Any] = []
        for op in raw:
            coerced = _coerce_op(op)
            if isinstance(coerced, Compose) and not coerced.record_params:
                flat.extend(coerced.ops)
            else:
                flat.append(coerced)
        self.ops: tuple[Any, ...] = tuple(flat)
        self.record_params = bool(record_params)
        self.warn_fusion_breaks = bool(warn_fusion_breaks)
        self.compile_custom_ops = bool(compile_custom_ops)
        if self.compile_custom_ops:
            _enable_compile_custom_ops(self)

    def __repr__(self) -> str:
        return f"Compose({', '.join(map(repr, self.ops))})"

    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self):
        return iter(self.ops)

    def __getitem__(self, idx):
        return self.ops[idx]

    @property
    def sources(self) -> tuple[str, ...]:
        """External input keys read by this pipeline (before being written by an earlier op)."""
        written: set[str] = set()
        srcs: list[str] = []
        seen: set[str] = set()
        for op in self.ops:
            for s in op.sources:
                root = s.split(".", 1)[0]
                if s not in written and root not in written and s not in seen:
                    srcs.append(s)
                    seen.add(s)
            for t in op.targets:
                written.add(t)
            for et in getattr(op, "extra_targets", ()):
                written.add(et)
        return tuple(srcs)

    @property
    def targets(self) -> tuple[str, ...]:
        """All output keys written by ops in this pipeline."""
        tgts: list[str] = []
        seen: set[str] = set()
        for op in self.ops:
            for t in (*op.targets, *getattr(op, "extra_targets", ())):
                if t not in seen:
                    tgts.append(t)
                    seen.add(t)
        return tuple(tgts)

    def signature(self) -> tuple:
        """Hashable signature of each op's type and settings, in order."""
        return tuple(op.signature() for op in self.ops)

    def draw(self, rng: np.random.Generator, shapes: Any) -> list[dict[str, Any]]:
        """Draw per-op parameter dicts for a batch.

        ``shapes`` may be an ``(N, ndim)`` array (single-stream mode) or a ``dict[str, np.ndarray]``
        mapping source keys to ``(N, ndim)`` shape arrays (multi-field mode).
        """
        if isinstance(shapes, Mapping):
            cur_map = {k: np.atleast_2d(np.asarray(v, dtype=np.int64)) for k, v in shapes.items()}
            default_shape = next(iter(cur_map.values())) if cur_map else np.zeros((1, 2), dtype=np.int64)
            params: list[dict[str, Any]] = []
            for op in self.ops:
                if isinstance(op, (Compose, MultiView, RandomApply, RandomChoice)):
                    p = op.draw(rng, cur_map)
                    if isinstance(op, Compose):
                        cur_map[op.targets[0]] = op.out_shape(p)
                    elif isinstance(op, MultiView):
                        for b_idx, (b_name, br, bp) in enumerate(zip(op.names, op.branches, p["branches"])):
                            prefix = b_name if op.is_named else f"{op.target}.{b_idx}"
                            if br.ops:
                                br_out = br.out_shape(bp)
                                for tgt in br.targets:
                                    cur_map[f"{prefix}.{tgt}"] = br_out
                    elif isinstance(op, (RandomApply, RandomChoice)):
                        src0 = op.sources[0]
                        in_s = cur_map.get(src0, default_shape)
                        out_s = np.asarray(op.out_shape(p, in_s), dtype=np.int64)
                        for tgt in op.targets:
                            cur_map[tgt] = out_s
                    params.append(p)  # type: ignore[arg-type]
                else:
                    src0 = op.sources[0]
                    in_s = cur_map.get(src0, default_shape)
                    p = op.draw(rng, in_s)
                    p["_in"] = in_s
                    params.append(p)
                    out_s = np.asarray(op.out_shape(p, in_s), dtype=np.int64)
                    for tgt in op.targets:
                        cur_map[tgt] = out_s
            return params

        cur = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        params = []
        for op in self.ops:
            p = op.draw(rng, cur)
            if isinstance(p, dict):
                p["_in"] = cur
            params.append(p)  # type: ignore[arg-type]
            if isinstance(op, Compose):
                cur = np.asarray(op.out_shape(p), dtype=np.int64)
            elif isinstance(op, MultiView):
                pass
            else:
                cur = np.asarray(op.out_shape(p, cur), dtype=np.int64)
        return params

    def out_shape(self, params: list[dict[str, Any]]) -> np.ndarray:
        if not self.ops:
            raise ValueError("an empty Compose has no output shape of its own")
        last_op, last_p = self.ops[-1], params[-1]
        if isinstance(last_op, Compose):
            return last_op.out_shape(last_p)  # type: ignore[arg-type]
        return np.asarray(last_op.out_shape(last_p, last_p["_in"]), dtype=np.int64)

    def _active_indices(self, source: str | None) -> list[int]:
        if source is None:
            if not self.ops:
                return []
            # If every op shares a single stream or there is only one source, trace all ops.
            srcs = self.sources
            if len(srcs) <= 1:
                return list(range(len(self.ops)))
            source = srcs[0]
        tracked: set[str] = {source}
        active: list[int] = []
        for idx, op in enumerate(self.ops):
            op_srcs = op.sources
            op_tgts = op.targets
            if any(s in tracked for s in op_srcs):
                active.append(idx)
                for s, t in zip(op_srcs, op_tgts):
                    if s in tracked:
                        tracked.add(t)
                if isinstance(op, MultiView):
                    tracked.update(op_tgts)
        return active

    def regions(
        self,
        params: list[dict[str, Any]],
        downstream: Regions | None = None,
        shapes: np.ndarray | None = None,
        *,
        source: str | None = None,
    ) -> Regions:
        """Propagate ``Regions`` backward through the chain to obtain the input boxes per sample."""
        if not self.ops:
            if downstream is not None:
                return downstream
            if shapes is not None:
                return Regions.full(shapes)
            raise ValueError("an empty Compose has no regions of its own")
        active = self._active_indices(source)
        if not active:
            if downstream is not None:
                return downstream
            if shapes is not None:
                return Regions.full(shapes)
            raise ValueError(f"No ops in Compose read source {source!r}")

        if downstream is None:
            last_idx = active[-1]
            last_op, last_p = self.ops[last_idx], params[last_idx]
            if isinstance(last_op, MultiView):
                cur = last_op.regions(last_p, source=source)
                active = active[:-1]
            else:
                last_out = np.asarray(last_op.out_shape(last_p, last_p["_in"]), dtype=np.int64)
                cur = Regions.full(last_out)
        else:
            cur = downstream

        for idx in reversed(active):
            op, p = self.ops[idx], params[idx]
            if isinstance(op, MultiView):
                cur = op.regions(p, cur, source=source)
            elif isinstance(op, Compose):
                cur = op.regions(p, cur, source=source)  # type: ignore[arg-type]
            else:
                cur = op.regions(p, cur, p["_in"])
        return cur

    def regions_by_source(self, params: list[dict[str, Any]]) -> dict[str, Regions]:
        """Required input ``Regions`` for every external source key."""
        return {s: self.regions(params, source=s) for s in self.sources}

    def region(self, params: list[dict[str, Any]], *, source: str | None = None) -> np.ndarray:
        """``(N, 2 * ndim)`` enclosing input bounding box per sample (compatible with ``Planner``)."""
        if not self.ops:
            raise ValueError("an empty Compose has no region of its own")
        active = self._active_indices(source)
        first_p = params[active[0]]
        in_shapes = first_p["_in"] if isinstance(first_p, dict) and "_in" in first_p else None
        return self.regions(params, source=source).bounding_boxes(in_shapes)

    def can_accept_region(self, *, source: str | None = None) -> bool:
        """True if this chain can start from a partial region (a crop reachable via origin-preserving ops)."""
        for idx in self._active_indices(source):
            op = self.ops[idx]
            if isinstance(op, RandomApply):
                if _node_preserves_origin(op.op):
                    continue
                return False
            if isinstance(op, RandomChoice):
                if all(getattr(sub, "crops", False) for sub in op.ops):
                    return True
                if all(_node_preserves_origin(sub) for sub in op.ops):
                    continue
                return False
            if isinstance(op, MultiView):
                return all(br.can_accept_region(source=source) for br in op.branches)
            if isinstance(op, Compose):
                if op.can_accept_region(source=source):
                    return True
                return False
            if getattr(op, "crops", False):
                return True
            if getattr(op, "preserves_origin", False) or getattr(op, "pointwise", False):
                continue
            return False
        return False

    def out_origin(
        self,
        params: list[dict[str, Any]],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        cur_origin = origin
        cur_spatial = in_spatial
        for op, p in zip(self.ops, params):
            cur_origin = op.out_origin(p, i, cur_origin, cur_spatial)
            if cur_origin is None:
                return None
            out_s = op.out_shape(p, p["_in"])[i]
            cur_spatial = tuple(int(v) for v in out_s)
        return cur_origin

    def _apply_tensor(self, x: Any, params: list[dict[str, Any]], i: int, origin=None) -> Any:
        cur_origin = None if origin is None else np.asarray(origin, dtype=np.int64)
        if cur_origin is not None and np.any(cur_origin != 0) and not self.can_accept_region():
            raise ValueError("this chain reads the whole input, so it cannot start from a region")
        for op_idx, (op, p) in enumerate(zip(self.ops, params)):
            nd = p["_in"].shape[1] if isinstance(p, dict) and "_in" in p else getattr(op, "ndim", 2)
            in_spatial = tuple(int(s) for s in x.shape[-nd:]) if hasattr(x, "shape") else ()
            if (
                isinstance(op, ColorJitter)
                and op.contrast_pivot == "view"
                and hasattr(x, "device")
                and len(in_spatial) == 2
            ):
                cmask = _sparse_contrast_mask(
                    self.ops, params, op_idx, None, in_spatial, device=x.device, sample_idx=i
                )
                x = op.apply(x, p, i, origin=cur_origin, contrast_mask=cmask)
            else:
                x = op.apply(x, p, i, origin=cur_origin)
            cur_origin = op.out_origin(p, i, cur_origin, in_spatial) if cur_origin is not None else None
        return x

    def _apply_dict(
        self,
        sample: Mapping[str, Any],
        params: list[dict[str, Any]],
        i: int,
        origin=None,
        *,
        record_params: bool = False,
    ) -> dict[str, Any]:
        out = dict(sample)
        origins: dict[str, np.ndarray | None] = {}
        if origin is not None:
            if isinstance(origin, Mapping):
                origins = {k: (None if v is None else np.asarray(v, dtype=np.int64)) for k, v in origin.items()}
            elif self.sources:
                origins[self.sources[0]] = np.asarray(origin, dtype=np.int64)

        for op_idx, (op, p) in enumerate(zip(self.ops, params)):
            if isinstance(op, (Compose, MultiView, RandomApply, RandomChoice)):
                op_orig = origins.get(op.sources[0]) if op.sources else None
                in_spatial: tuple[int, ...] = ()
                if op_orig is not None and op.sources:
                    val0 = get_path(out, op.sources[0])
                    if hasattr(val0, "shape"):
                        in_spatial = tuple(int(s) for s in val0.shape[-len(op_orig) :])
                out = op.apply(out, p, i, origin=op_orig, record_params=False)
                new_orig = (
                    op.out_origin(p, i, op_orig, in_spatial)
                    if (op_orig is not None and not isinstance(op, MultiView))
                    else None
                )
                for tgt in op.targets:
                    origins[tgt] = new_orig
            else:
                first_val = None
                nd = p["_in"].shape[1] if "_in" in p else op.ndim
                for idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                    val = get_path(out, src)
                    orig = origins.get(src)
                    in_spatial = tuple(int(s) for s in val.shape[-nd:]) if hasattr(val, "shape") else ()
                    interp = op.interpolation_for(src, idx)
                    if (
                        isinstance(op, ColorJitter)
                        and op.contrast_pivot == "view"
                        and hasattr(val, "device")
                        and len(in_spatial) == 2
                    ):
                        cmask = _sparse_contrast_mask(
                            self.ops, params, op_idx, tgt, in_spatial, device=val.device, sample_idx=i
                        )
                        res = op.apply(val, p, i, origin=orig, key=src, interpolation=interp, contrast_mask=cmask)
                    else:
                        res = op.apply(val, p, i, origin=orig, key=src, interpolation=interp)
                    if first_val is None:
                        first_val = val
                    out = set_path(out, tgt, res)
                    origins[tgt] = op.out_origin(p, i, orig, in_spatial) if orig is not None else None
                if op.extra_targets:
                    for ek, ev in zip(op.extra_targets, op.extra_outputs(p, i, first_val)):
                        out = set_path(out, ek, ev)

        if record_params:
            out["_params"] = _extract_params_tree(self, params, i)
        return out

    def apply(
        self,
        x: Any,
        params: list[dict[str, Any]],
        i: int,
        origin=None,
        *,
        record_params: bool | None = None,
    ) -> Any:
        """Apply sample ``i`` through every op (handles both plain dicts and raw tensors)."""
        rec = self.record_params if record_params is None else bool(record_params)
        if isinstance(x, Mapping):
            return self._apply_dict(x, params, i, origin=origin, record_params=rec)
        return self._apply_tensor(x, params, i, origin=origin)

    def apply_batch(
        self,
        xs: Any,
        params: list[dict[str, Any]] | None = None,
        origins=None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        """Apply every sample in a batch (dict of batched CPU/GPU tensors, list of dicts, or list of tensors).

        When ``params is None``, parameters are drawn automatically from ``rng``. Batched tensor dicts run
        vectorized PyTorch kernels on their current device (CPU or GPU) with zero disk decode or CPU transfers.
        """
        rec = self.record_params if record_params is None else bool(record_params)
        _check_fusion_breaks_once(self)
        if isinstance(xs, Mapping):
            n = _batch_size_of(xs)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                params = self.draw(rng, _shapes_from_batch(self, xs))
            if origins is None and _is_batched_tensor_mapping(xs, self.sources):
                return self._apply_batch_dict_vectorized(xs, params, n, record_params=rec)
            items = []
            for i in range(n):
                sample_i = {k: v[i] for k, v in xs.items()}
                orig_i = (
                    None
                    if origins is None
                    else (origins[i] if not isinstance(origins, Mapping) else {k: v[i] for k, v in origins.items()})
                )
                items.append(self.apply(sample_i, params, i, origin=orig_i, record_params=rec))
            return _stack_batch_outputs(items)

        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            nd = (
                self.ops[0]._spatial_ndim(xs[0] if len(xs) > 0 else xs)
                if self.ops and isinstance(self.ops[0], Op)
                else 2
            )
            if hasattr(xs, "shape") and len(xs.shape) > nd:
                sp = tuple(int(d) for d in xs.shape[-nd:])
                shapes_arr = np.broadcast_to(np.array(sp, dtype=np.int64), (len(xs), nd)).copy()
            else:
                shapes_arr = np.concatenate([spatial_shape_of(x, nd) for x in xs], axis=0)
            params = self.draw(rng, shapes_arr)

        if origins is None and hasattr(xs, "shape") and hasattr(xs, "device"):
            cur = xs
            for op_idx, (op, p) in enumerate(zip(self.ops, params)):
                if isinstance(op, ColorJitter) and op.contrast_pivot == "view" and len(cur.shape) >= 4:
                    cmask = _sparse_contrast_mask(
                        self.ops, params, op_idx, None, (int(cur.shape[-2]), int(cur.shape[-1])), device=cur.device
                    )
                    cur = op.apply_batch_tensor(cur, p, contrast_mask=cmask)
                elif isinstance(op, Op):
                    cur = op.apply_batch_tensor(cur, p)
                else:
                    cur = op.apply_batch(cur, p)
            return cur

        items = [
            self.apply(x, params, i, origin=None if origins is None else origins[i], record_params=rec)
            for i, x in enumerate(xs)
        ]
        return _stack_batch_outputs(items)

    def _apply_batch_dict_vectorized(
        self,
        batch: Mapping[str, Any],
        params: list[dict[str, Any]],
        n: int,
        *,
        record_params: bool = False,
    ) -> dict[str, Any]:
        out = dict(batch)
        for op_idx, (op, p) in enumerate(zip(self.ops, params)):
            if isinstance(op, (Compose, MultiView, RandomApply, RandomChoice)):
                out = op.apply_batch(out, p, record_params=False)
            else:
                first_val = None
                for idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                    val = get_path(out, src)
                    interp = op.interpolation_for(src, idx)
                    if (
                        isinstance(op, ColorJitter)
                        and op.contrast_pivot == "view"
                        and hasattr(val, "device")
                        and hasattr(val, "shape")
                        and len(val.shape) >= 4
                    ):
                        cmask = _sparse_contrast_mask(
                            self.ops, params, op_idx, tgt, (int(val.shape[-2]), int(val.shape[-1])), device=val.device
                        )
                        res = op.apply_batch_tensor(val, p, key=src, interpolation=interp, contrast_mask=cmask)
                    else:
                        res = op.apply_batch_tensor(val, p, key=src, interpolation=interp)
                    if first_val is None:
                        first_val = val
                    out = set_path(out, tgt, res)
                if op.extra_targets:
                    for ek, ev in zip(op.extra_targets, op.extra_outputs_batch(p, first_val)):
                        out = set_path(out, ek, ev)
        if record_params:
            out["_params"] = [_extract_params_tree(self, params, i) for i in range(n)]
        return out

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        """Single-sample execution on a plain Python dict or raw tensor (matches batched reference)."""
        rng = np.random.default_rng() if rng is None else rng
        _check_fusion_breaks_once(self)
        if isinstance(sample, Mapping):
            shapes = _shapes_from_sample(self, sample)
            params = self.draw(rng, shapes)
            return self.apply(sample, params, 0, record_params=record_params)
        nd = self.ops[0]._spatial_ndim(sample) if self.ops and isinstance(self.ops[0], Op) else 2
        shapes_arr = spatial_shape_of(sample, nd)
        params = self.draw(rng, shapes_arr)
        return self.apply(sample, params, 0, record_params=record_params)

    def compile(
        self,
        *,
        input_keys: Sequence[str] | None = None,
        record_params: bool | None = None,
        warn_fusion_breaks: bool = True,
    ):
        """Compile this pipeline into integer tensor slots (zero dict lookups in the hot loop)."""
        from .compiler import compile_pipeline

        rec = self.record_params if record_params is None else bool(record_params)
        return compile_pipeline(self, input_keys=input_keys, record_params=rec, warn_fusion_breaks=warn_fusion_breaks)

    def explain(self, *, input_shape: Sequence[int] | None = None, emit_warnings: bool = True):
        """Static explanation of decode pushdown, fusion sites, and any fusion breaks."""
        from .explain import explain

        return explain(self, input_shape=input_shape, emit_warnings=emit_warnings)


Chain = Compose


class MultiView:
    """Fixed-arity fanout producing multiple transformed views from one decoded input.

    Accepts either:

    - a ``Sequence`` of branches (e.g. ``MultiView([global1, global2, local1, ...])``), returning
      ``{"views": [out_0, out_1, ...], ...}`` (so dotted paths like ``"views.0.image"`` address view 0), or
    - a ``Mapping`` of named branches (e.g. ``MultiView({"global": tf_g, "local": tf_l})``), returning
      ``{"global": out_g, "local": out_l, ...}``.

    ``regions()`` computes the union of all branches' backward ``Regions`` so a codec decodes overlapping
    MCUs / chunks at most once per sample.
    """

    def __init__(
        self,
        views: Mapping[str, Any] | Sequence[Any],
        *,
        target: str = "views",
        keep_unused: bool = True,
        record_params: bool = False,
    ):
        if isinstance(views, Mapping):
            if not views:
                raise ValueError("MultiView requires at least one view branch")
            self.is_named = True
            self.names: tuple[str, ...] = tuple(str(k) for k in views)
            raw_branches = list(views.values())
        elif isinstance(views, Sequence) and not isinstance(views, (str, bytes)):
            if not views:
                raise ValueError("MultiView requires at least one view branch")
            self.is_named = False
            self.names = tuple(f"view_{i}" for i in range(len(views)))
            raw_branches = list(views)
        else:
            raise TypeError(f"MultiView expects a Mapping or Sequence of transforms, got {type(views).__name__}")

        self.branches: tuple[Compose, ...] = tuple(b if isinstance(b, Compose) else Compose(b) for b in raw_branches)
        self.target = str(target)
        self.keep_unused = bool(keep_unused)
        self.record_params = bool(record_params)

    def __len__(self) -> int:
        return len(self.branches)

    def __repr__(self) -> str:
        if self.is_named:
            inner = ", ".join(f"{k!r}: {b!r}" for k, b in zip(self.names, self.branches))
            return f"MultiView({{{inner}}})"
        return f"MultiView([{', '.join(map(repr, self.branches))}])"

    @property
    def sources(self) -> tuple[str, ...]:
        srcs: list[str] = []
        seen: set[str] = set()
        for b in self.branches:
            for s in b.sources:
                if s not in seen:
                    srcs.append(s)
                    seen.add(s)
        return tuple(srcs)

    @property
    def targets(self) -> tuple[str, ...]:
        if self.is_named:
            return self.names
        return (self.target,)

    def signature(self) -> tuple:
        if self.is_named:
            return ("MultiView", tuple((name, b.signature()) for name, b in zip(self.names, self.branches)))
        return ("MultiView", tuple(b.signature() for b in self.branches))

    def draw(self, rng: np.random.Generator, shapes: Any) -> dict[str, Any]:
        branch_params = [b.draw(rng, shapes) for b in self.branches]
        if isinstance(shapes, Mapping):
            in_s = {k: np.atleast_2d(np.asarray(v, dtype=np.int64)) for k, v in shapes.items()}
        else:
            in_s = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        return {"branches": branch_params, "_in": in_s}

    def regions(
        self,
        params: dict[str, Any],
        downstream: Regions | None = None,
        shapes: np.ndarray | None = None,
        *,
        source: str | None = None,
    ) -> Regions:
        """Union of every branch's required input ``Regions`` (deduplicated downstream by ``cover_grid``)."""
        branch_regions: list[Regions] = []
        for b, bp in zip(self.branches, params["branches"]):
            if source is not None and source not in b.sources:
                continue
            branch_regions.append(b.regions(bp, source=source))
        if not branch_regions:
            if shapes is not None:
                return Regions.full(shapes)
            raise ValueError(f"No MultiView branch reads source {source!r}")
        return Regions.union(branch_regions)

    def region(self, params: dict[str, Any], *, source: str | None = None) -> np.ndarray:
        in_s = params.get("_in")
        if isinstance(in_s, Mapping):
            key = source if source is not None else self.sources[0]
            in_s = in_s.get(key)
        return self.regions(params, source=source).bounding_boxes(in_s)

    def out_origin(
        self,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        return None

    def _branch_dict_output(
        self, branch: Compose, sample: Mapping[str, Any], bp: list[dict[str, Any]], i: int, origin=None
    ) -> dict[str, Any]:
        full_out = branch.apply(sample, bp, i, origin=origin, record_params=branch.record_params)
        branch_keys = list(branch.targets)
        if branch.record_params and "_params" in full_out:
            branch_keys.append("_params")
        view_dict: dict[str, Any] = {}
        for k in branch_keys:
            if has_path(full_out, k):
                view_dict = set_path(view_dict, k, get_path(full_out, k))
        return view_dict

    def apply(
        self,
        x: Any,
        params: dict[str, Any],
        i: int,
        origin=None,
        *,
        record_params: bool | None = None,
    ) -> Any:
        rec = self.record_params if record_params is None else bool(record_params)
        if isinstance(x, Mapping):
            consumed_roots = {s.split(".", 1)[0] for s in self.sources}
            out: dict[str, Any] = {}
            if self.keep_unused:
                for k, v in x.items():
                    if k not in consumed_roots and k != "_params":
                        out[k] = v
            if self.is_named:
                for name, b, bp in zip(self.names, self.branches, params["branches"]):
                    out[name] = self._branch_dict_output(b, x, bp, i, origin=origin)
            else:
                out[self.target] = [
                    self._branch_dict_output(b, x, bp, i, origin=origin)
                    for b, bp in zip(self.branches, params["branches"])
                ]
            if rec:
                out["_params"] = _extract_params_tree(self, params, i)
            return out

        # Raw tensor input
        if self.is_named:
            return {
                name: b.apply(x, bp, i, origin=origin)
                for name, b, bp in zip(self.names, self.branches, params["branches"])
            }
        return [b.apply(x, bp, i, origin=origin) for b, bp in zip(self.branches, params["branches"])]

    def _branch_batch_dict_output(
        self, branch: Compose, batch: Mapping[str, Any], bp: list[dict[str, Any]], n: int
    ) -> dict[str, Any]:
        full_out = branch.apply_batch(batch, bp, record_params=branch.record_params)
        branch_keys = list(branch.targets)
        if branch.record_params and "_params" in full_out:
            branch_keys.append("_params")
        view_dict: dict[str, Any] = {}
        for k in branch_keys:
            if has_path(full_out, k):
                view_dict = set_path(view_dict, k, get_path(full_out, k))
        return view_dict

    def apply_batch(
        self,
        xs: Any,
        params: dict[str, Any] | None = None,
        origins=None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        rec = self.record_params if record_params is None else bool(record_params)
        _check_fusion_breaks_once(self)
        if isinstance(xs, Mapping):
            n = _batch_size_of(xs)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                params = self.draw(rng, _shapes_from_batch(self, xs))
            if origins is None and _is_batched_tensor_mapping(xs, self.sources):
                consumed_roots = {s.split(".", 1)[0] for s in self.sources}
                out: dict[str, Any] = {}
                if self.keep_unused:
                    for k, v in xs.items():
                        if k not in consumed_roots and k != "_params":
                            out[k] = v
                if self.is_named:
                    for name, b, bp in zip(self.names, self.branches, params["branches"]):
                        out[name] = self._branch_batch_dict_output(b, xs, bp, n)
                else:
                    out[self.target] = [
                        self._branch_batch_dict_output(b, xs, bp, n)
                        for b, bp in zip(self.branches, params["branches"])
                    ]
                if rec:
                    out["_params"] = [_extract_params_tree(self, params, i) for i in range(n)]
                return out
            items = [
                self.apply(
                    {k: v[i] for k, v in xs.items()},
                    params,
                    i,
                    origin=None if origins is None else origins[i],
                    record_params=rec,
                )
                for i in range(n)
            ]
            return _stack_batch_outputs(items)

        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            if hasattr(xs, "shape") and len(xs.shape) > 2:
                shapes_arr = np.broadcast_to(np.array(xs.shape[-2:], dtype=np.int64), (len(xs), 2)).copy()
            else:
                shapes_arr = np.concatenate([spatial_shape_of(x, 2) for x in xs], axis=0)
            params = self.draw(rng, shapes_arr)

        if origins is None and hasattr(xs, "shape") and hasattr(xs, "device"):
            if self.is_named:
                return {
                    name: b.apply_batch(xs, bp) for name, b, bp in zip(self.names, self.branches, params["branches"])
                }
            return [b.apply_batch(xs, bp) for b, bp in zip(self.branches, params["branches"])]

        items = [
            self.apply(x, params, i, origin=None if origins is None else origins[i], record_params=rec)
            for i, x in enumerate(xs)
        ]
        return _stack_batch_outputs(items)

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        rng = np.random.default_rng() if rng is None else rng
        _check_fusion_breaks_once(self)
        if isinstance(sample, Mapping):
            shapes = _shapes_from_sample(self, sample)
            params = self.draw(rng, shapes)
            return self.apply(sample, params, 0, record_params=record_params)
        shapes_arr = spatial_shape_of(sample, 2)
        params = self.draw(rng, shapes_arr)
        return self.apply(sample, params, 0, record_params=record_params)

    def compile(
        self,
        *,
        input_keys: Sequence[str] | None = None,
        record_params: bool | None = None,
        warn_fusion_breaks: bool = True,
    ):
        from .compiler import compile_pipeline

        rec = self.record_params if record_params is None else bool(record_params)
        return compile_pipeline(self, input_keys=input_keys, record_params=rec, warn_fusion_breaks=warn_fusion_breaks)

    def explain(self, *, input_shape: Sequence[int] | None = None, emit_warnings: bool = True):
        from .explain import explain

        return explain(self, input_shape=input_shape, emit_warnings=emit_warnings)


class RandomApply:
    """Apply ``op`` (or a sequence of ops) with probability ``p`` per sample."""

    def __init__(self, op: Any, p: float = 0.5, *, record_params: bool = False):
        if isinstance(op, (list, tuple)):
            op = Compose(op)
        self.op = _coerce_op(op)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = float(p)
        self.record_params = bool(record_params)

    def __repr__(self) -> str:
        return f"RandomApply({self.op!r}, p={self.p})"

    @property
    def sources(self) -> tuple[str, ...]:
        return self.op.sources

    @property
    def targets(self) -> tuple[str, ...]:
        return self.op.targets

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return getattr(self.op, "extra_targets", ())

    def signature(self) -> tuple:
        return ("RandomApply", self.p, self.op.signature())

    def draw(self, rng: np.random.Generator, shapes: Any) -> dict[str, Any]:
        if isinstance(shapes, Mapping):
            ref = next(iter(shapes.values()))
            in_s = np.atleast_2d(np.asarray(shapes.get(self.sources[0], ref), dtype=np.int64))
            n = len(in_s)
            draw_arg = shapes if isinstance(self.op, (Compose, MultiView, RandomApply, RandomChoice)) else in_s
        else:
            in_s = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
            n = len(in_s)
            draw_arg = in_s
        apply_mask = rng.random(n) < self.p
        inner = self.op.draw(rng, draw_arg)
        if isinstance(inner, dict) and "_in" not in inner:
            inner["_in"] = in_s
        return {"apply": apply_mask, "inner": inner, "_in": in_s}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        if isinstance(self.op, Compose):
            inner_s = self.op.out_shape(params["inner"])
        else:
            inner_s = np.asarray(self.op.out_shape(params["inner"], shapes), dtype=np.int64)
        return np.where(params["apply"][:, None], inner_s, shapes).astype(np.int64)

    def regions(
        self,
        params: dict[str, Any],
        downstream: Regions | None = None,
        shapes: np.ndarray | None = None,
    ) -> Regions:
        in_s = params["_in"] if shapes is None else shapes
        ds = Regions.full(self.out_shape(params, in_s)) if downstream is None else downstream
        if isinstance(self.op, Compose):
            applied_reg = self.op.regions(params["inner"], ds)
        else:
            applied_reg = self.op.regions(params["inner"], ds, in_s)
        skipped_reg = ds.clip(in_s)
        return Regions.select(params["apply"], applied_reg, skipped_reg)

    def out_origin(
        self, params: dict[str, Any], i: int, origin: np.ndarray | None, in_spatial: tuple[int, ...]
    ) -> np.ndarray | None:
        if origin is None or not params["apply"][i]:
            return origin
        return self.op.out_origin(params["inner"], i, origin, in_spatial)

    def apply(
        self,
        x: Any,
        params: dict[str, Any],
        i: int,
        origin=None,
        *,
        record_params: bool | None = None,
    ) -> Any:
        rec = self.record_params if record_params is None else bool(record_params)
        if params["apply"][i]:
            if isinstance(x, Mapping):
                if isinstance(self.op, Op):
                    out = self.op.apply_sample(x, params["inner"], i, origin=origin, record_params=False)
                else:
                    out = self.op.apply(x, params["inner"], i, origin=origin, record_params=False)
                if rec:
                    out["_params"] = _extract_params_tree(self, params, i)
                return out
            return self.op.apply(x, params["inner"], i, origin=origin)
        if isinstance(x, Mapping):
            out = dict(x)
            if rec:
                out["_params"] = _extract_params_tree(self, params, i)
            return out
        return x

    def apply_batch(
        self,
        xs: Any,
        params: dict[str, Any] | None = None,
        origins=None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        rec = self.record_params if record_params is None else bool(record_params)
        _check_fusion_breaks_once(self)
        if isinstance(xs, Mapping):
            n = _batch_size_of(xs)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                params = self.draw(rng, _shapes_from_batch(self, xs))
            mask = params["apply"]
            if origins is None and _is_batched_tensor_mapping(xs, self.sources):
                if not np.any(mask):
                    out = dict(xs)
                    if rec:
                        out["_params"] = [_extract_params_tree(self, params, i) for i in range(n)]
                    return out
                if np.all(mask):
                    out = self.op.apply_batch(xs, params["inner"], record_params=False)
                    if rec:
                        out["_params"] = [_extract_params_tree(self, params, i) for i in range(n)]
                    return out
                cand = self.op.apply_batch(xs, params["inner"], record_params=False)
                out = dict(xs)
                import torch

                for tgt in (*self.targets, *self.extra_targets):
                    new_v = get_path(cand, tgt)
                    if has_path(xs, tgt):
                        old_v = get_path(xs, tgt)
                        if (
                            isinstance(new_v, torch.Tensor)
                            and isinstance(old_v, torch.Tensor)
                            and new_v.shape == old_v.shape
                        ):
                            m_t = torch.as_tensor(mask, device=new_v.device, dtype=torch.bool).view(
                                n, *([1] * (new_v.ndim - 1))
                            )
                            old_cast = old_v.to(dtype=new_v.dtype) if old_v.dtype != new_v.dtype else old_v
                            out = set_path(out, tgt, torch.where(m_t, new_v, old_cast))
                            continue
                    out = set_path(out, tgt, new_v)
                if rec:
                    out["_params"] = [_extract_params_tree(self, params, i) for i in range(n)]
                return out
            items = [
                self.apply(
                    {k: v[i] for k, v in xs.items()},
                    params,
                    i,
                    origin=None if origins is None else origins[i],
                    record_params=rec,
                )
                for i in range(n)
            ]
            return _stack_batch_outputs(items)

        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            nd = self.op._spatial_ndim(xs[0] if len(xs) > 0 else xs) if isinstance(self.op, Op) else 2
            shapes_arr = (
                np.broadcast_to(np.array(xs.shape[-nd:], dtype=np.int64), (len(xs), nd)).copy()
                if hasattr(xs, "shape") and len(xs.shape) > nd
                else np.concatenate([spatial_shape_of(x, nd) for x in xs], axis=0)
            )
            params = self.draw(rng, shapes_arr)
        items = [
            self.apply(x, params, i, origin=None if origins is None else origins[i], record_params=rec)
            for i, x in enumerate(xs)
        ]
        return _stack_batch_outputs(items)

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        rng = np.random.default_rng() if rng is None else rng
        _check_fusion_breaks_once(self)
        if isinstance(sample, Mapping):
            shapes = _shapes_from_sample(self, sample)
            params = self.draw(rng, shapes)
            return self.apply(sample, params, 0, record_params=record_params)
        nd = self.op._spatial_ndim(sample) if isinstance(self.op, Op) else 2
        shapes_arr = spatial_shape_of(sample, nd)
        params = self.draw(rng, shapes_arr)
        return self.apply(sample, params, 0, record_params=record_params)

    def compile(
        self,
        *,
        input_keys: Sequence[str] | None = None,
        record_params: bool | None = None,
        warn_fusion_breaks: bool = True,
    ):
        from .compiler import compile_pipeline

        rec = self.record_params if record_params is None else bool(record_params)
        return compile_pipeline(self, input_keys=input_keys, record_params=rec, warn_fusion_breaks=warn_fusion_breaks)

    def explain(self, *, input_shape: Sequence[int] | None = None, emit_warnings: bool = True):
        from .explain import explain

        return explain(self, input_shape=input_shape, emit_warnings=emit_warnings)


class RandomChoice:
    """Choose one transform from ``ops`` per sample according to optional weights ``p``."""

    def __init__(self, ops: Sequence[Any], p: Sequence[float] | None = None, *, record_params: bool = False):
        if not ops:
            raise ValueError("RandomChoice requires at least one op")
        self.ops: tuple[Any, ...] = tuple(_coerce_op(op) for op in ops)
        if p is None:
            self.probs: tuple[float, ...] = tuple(1.0 / len(self.ops) for _ in self.ops)
        else:
            probs = np.asarray(p, dtype=np.float64)
            if len(probs) != len(self.ops) or np.any(probs < 0) or probs.sum() <= 0:
                raise ValueError(f"Invalid probabilities {p!r} for {len(self.ops)} choices")
            probs = probs / probs.sum()
            self.probs = tuple(float(v) for v in probs)
        self.record_params = bool(record_params)

    def __repr__(self) -> str:
        return f"RandomChoice({list(self.ops)!r}, p={list(self.probs)!r})"

    @property
    def sources(self) -> tuple[str, ...]:
        srcs: list[str] = []
        seen: set[str] = set()
        for op in self.ops:
            for s in op.sources:
                if s not in seen:
                    srcs.append(s)
                    seen.add(s)
        return tuple(srcs)

    @property
    def targets(self) -> tuple[str, ...]:
        tgts: list[str] = []
        seen: set[str] = set()
        for op in self.ops:
            for t in op.targets:
                if t not in seen:
                    tgts.append(t)
                    seen.add(t)
        return tuple(tgts)

    @property
    def extra_targets(self) -> tuple[str, ...]:
        extras: list[str] = []
        seen: set[str] = set()
        for op in self.ops:
            for et in getattr(op, "extra_targets", ()):
                if et not in seen:
                    extras.append(et)
                    seen.add(et)
        return tuple(extras)

    def signature(self) -> tuple:
        return ("RandomChoice", self.probs, tuple(op.signature() for op in self.ops))

    def draw(self, rng: np.random.Generator, shapes: Any) -> dict[str, Any]:
        if isinstance(shapes, Mapping):
            ref = next(iter(shapes.values()))
            in_s = np.atleast_2d(np.asarray(shapes.get(self.sources[0], ref), dtype=np.int64))
            n = len(in_s)
        else:
            in_s = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
            n = len(in_s)
        choice = rng.choice(len(self.ops), size=n, p=self.probs).astype(np.int64)
        inner = []
        for op in self.ops:
            if isinstance(shapes, Mapping):
                op_in = np.atleast_2d(np.asarray(shapes.get(op.sources[0], in_s), dtype=np.int64))
                draw_arg = shapes if isinstance(op, (Compose, MultiView, RandomApply, RandomChoice)) else op_in
            else:
                op_in = in_s
                draw_arg = in_s
            p_k = op.draw(rng, draw_arg)
            if isinstance(p_k, dict) and "_in" not in p_k:
                p_k["_in"] = op_in
            inner.append(p_k)
        return {"choice": choice, "inner": inner, "_in": in_s}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        choice = params["choice"]
        out = np.empty_like(shapes, dtype=np.int64)
        for k, (op, p_k) in enumerate(zip(self.ops, params["inner"])):
            sel = choice == k
            if np.any(sel):
                s_k = (
                    op.out_shape(p_k)
                    if isinstance(op, Compose)
                    else np.asarray(op.out_shape(p_k, shapes), dtype=np.int64)
                )
                out[sel] = s_k[sel]
        return out

    def regions(
        self,
        params: dict[str, Any],
        downstream: Regions | None = None,
        shapes: np.ndarray | None = None,
    ) -> Regions:
        in_s = params["_in"] if shapes is None else shapes
        ds = Regions.full(self.out_shape(params, in_s)) if downstream is None else downstream
        branch_regs = [
            op.regions(p_k, ds) if isinstance(op, Compose) else op.regions(p_k, ds, in_s)
            for op, p_k in zip(self.ops, params["inner"])
        ]
        return Regions.choose(params["choice"], branch_regs)

    def out_origin(
        self, params: dict[str, Any], i: int, origin: np.ndarray | None, in_spatial: tuple[int, ...]
    ) -> np.ndarray | None:
        if origin is None:
            return None
        k = int(params["choice"][i])
        return self.ops[k].out_origin(params["inner"][k], i, origin, in_spatial)

    def apply(
        self,
        x: Any,
        params: dict[str, Any],
        i: int,
        origin=None,
        *,
        record_params: bool | None = None,
    ) -> Any:
        rec = self.record_params if record_params is None else bool(record_params)
        k = int(params["choice"][i])
        op, p_k = self.ops[k], params["inner"][k]
        if isinstance(x, Mapping):
            if isinstance(op, Op):
                out = op.apply_sample(x, p_k, i, origin=origin, record_params=False)
            else:
                out = op.apply(x, p_k, i, origin=origin, record_params=False)
            if rec:
                out["_params"] = _extract_params_tree(self, params, i)
            return out
        return op.apply(x, p_k, i, origin=origin)

    def apply_batch(
        self,
        xs: Any,
        params: dict[str, Any] | None = None,
        origins=None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        rec = self.record_params if record_params is None else bool(record_params)
        _check_fusion_breaks_once(self)
        if isinstance(xs, Mapping):
            n = _batch_size_of(xs)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                params = self.draw(rng, _shapes_from_batch(self, xs))
            choice = params["choice"]
            if origins is None and _is_batched_tensor_mapping(xs, self.sources):
                import torch

                out = dict(xs)
                cands = [op.apply_batch(xs, p_k, record_params=False) for op, p_k in zip(self.ops, params["inner"])]
                for tgt in (*self.targets, *self.extra_targets):
                    vals = [get_path(c, tgt) if has_path(c, tgt) else None for c in cands]
                    first = next((v for v in vals if v is not None), None)
                    if isinstance(first, torch.Tensor) and all(
                        isinstance(v, torch.Tensor) and v.shape == first.shape for v in vals
                    ):
                        res = first.clone()
                        for k, v in enumerate(vals):
                            sel = choice == k
                            if np.any(sel):
                                m_t = torch.as_tensor(sel, device=res.device, dtype=torch.bool).view(
                                    n, *([1] * (res.ndim - 1))
                                )
                                res = torch.where(m_t, v.to(dtype=res.dtype), res)
                        out = set_path(out, tgt, res)
                    else:
                        out = set_path(out, tgt, _stack_batch_outputs([vals[int(choice[i])][i] for i in range(n)]))
                if rec:
                    out["_params"] = [_extract_params_tree(self, params, i) for i in range(n)]
                return out
            items = [
                self.apply(
                    {k: v[i] for k, v in xs.items()},
                    params,
                    i,
                    origin=None if origins is None else origins[i],
                    record_params=rec,
                )
                for i in range(n)
            ]
            return _stack_batch_outputs(items)

        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            nd = self.ops[0]._spatial_ndim(xs[0] if len(xs) > 0 else xs) if isinstance(self.ops[0], Op) else 2
            shapes_arr = (
                np.broadcast_to(np.array(xs.shape[-nd:], dtype=np.int64), (len(xs), nd)).copy()
                if hasattr(xs, "shape") and len(xs.shape) > nd
                else np.concatenate([spatial_shape_of(x, nd) for x in xs], axis=0)
            )
            params = self.draw(rng, shapes_arr)
        items = [
            self.apply(x, params, i, origin=None if origins is None else origins[i], record_params=rec)
            for i, x in enumerate(xs)
        ]
        return _stack_batch_outputs(items)

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        rng = np.random.default_rng() if rng is None else rng
        _check_fusion_breaks_once(self)
        if isinstance(sample, Mapping):
            shapes = _shapes_from_sample(self, sample)
            params = self.draw(rng, shapes)
            return self.apply(sample, params, 0, record_params=record_params)
        nd = self.ops[0]._spatial_ndim(sample) if isinstance(self.ops[0], Op) else 2
        shapes_arr = spatial_shape_of(sample, nd)
        params = self.draw(rng, shapes_arr)
        return self.apply(sample, params, 0, record_params=record_params)

    def compile(
        self,
        *,
        input_keys: Sequence[str] | None = None,
        record_params: bool | None = None,
        warn_fusion_breaks: bool = True,
    ):
        from .compiler import compile_pipeline

        rec = self.record_params if record_params is None else bool(record_params)
        return compile_pipeline(self, input_keys=input_keys, record_params=rec, warn_fusion_breaks=warn_fusion_breaks)

    def explain(self, *, input_shape: Sequence[int] | None = None, emit_warnings: bool = True):
        from .explain import explain

        return explain(self, input_shape=input_shape, emit_warnings=emit_warnings)
