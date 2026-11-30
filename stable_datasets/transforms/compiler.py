"""Plan-time slot compiler: maps string keys (flat and dotted paths) to integer slots once so the compiled
hot loop performs zero Python dict lookups.

Usage::

    compiled = compile_pipeline(tf, input_keys=["image", "mask", "label"])
    slots = compiled.ingest(sample)                     # boundary: read input dict once into flat list
    out_slots = compiled.run_slots(slots, params, i)    # hot loop: pure integer indexing, zero dict lookups
    out_dict = compiled.materialize(out_slots)          # boundary: build output plain dict from static template
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ._custom_ops import custom_ops_reference
from ._paths import get_segments, parse_path
from .combinators import (
    Compose,
    MultiView,
    RandomApply,
    RandomChoice,
    _batch_size_of,
    _coerce_op,
    _extract_params_tree,
    _is_batched_tensor_mapping,
    _shapes_from_batch,
    _shapes_from_sample,
    _sparse_contrast_mask,
    _stack_batch_outputs,
)
from .ops import ColorJitter, Op


class _SlotTable:
    """Interns flat and dotted key strings into dense integer slot IDs ``0 .. N - 1``."""

    def __init__(self) -> None:
        self._key_to_slot: dict[str, int] = {}
        self._slot_to_key: list[str] = []

    def intern(self, key: str) -> int:
        slot = self._key_to_slot.get(key)
        if slot is None:
            slot = len(self._slot_to_key)
            self._key_to_slot[key] = slot
            self._slot_to_key.append(key)
        return slot

    def get(self, key: str) -> int | None:
        return self._key_to_slot.get(key)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._slot_to_key)

    def __len__(self) -> int:
        return len(self._slot_to_key)


@dataclass(frozen=True)
class _OpStep:
    op: Op
    in_slots: tuple[int, ...]
    out_slots: tuple[int, ...]
    extra_out_slots: tuple[int, ...]
    interp_modes: tuple[str | None, ...]
    ndim: int


@dataclass(frozen=True)
class _RandomApplyStep:
    op: RandomApply
    inner_steps: tuple[Any, ...]
    inner_is_compose: bool


@dataclass(frozen=True)
class _RandomChoiceStep:
    op: RandomChoice
    branch_steps: tuple[tuple[Any, ...], ...]
    branch_is_compose: tuple[bool, ...]


@dataclass(frozen=True)
class _MultiViewBranchPlan:
    name: str
    num_local_slots: int
    # (parent_slot, local_slot) pairs copied before executing the branch
    in_copies: tuple[tuple[int, int], ...]
    steps: tuple[Any, ...]
    # (local_slot, parent_slot) pairs copied out after executing the branch
    out_copies: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _MultiViewStep:
    op: MultiView
    branches: tuple[_MultiViewBranchPlan, ...]


@dataclass(frozen=True)
class _OutputNode:
    """Static egress template turning a flat slot list back into a plain Python dict/list."""

    kind: str  # "slot" | "dict" | "list"
    slot: int = -1
    entries: tuple[tuple[str, _OutputNode], ...] = ()
    items: tuple[_OutputNode, ...] = ()

    def build(self, slots: list[Any]) -> Any:
        if self.kind == "slot":
            return slots[self.slot]
        if self.kind == "dict":
            return {k: child.build(slots) for k, child in self.entries}
        return [child.build(slots) for child in self.items]


def _compile_steps(node: Any, table: _SlotTable) -> tuple[Any, ...]:
    """Recursively compile an Op / combinator tree into integer-slot instructions."""
    if isinstance(node, Compose):
        steps: list[Any] = []
        for sub in node.ops:
            steps.extend(_compile_steps(sub, table))
        return tuple(steps)

    if isinstance(node, MultiView):
        branch_plans: list[_MultiViewBranchPlan] = []
        for idx, (name, br) in enumerate(zip(node.names, node.branches)):
            local_table = _SlotTable()
            in_copies: list[tuple[int, int]] = []
            for src in br.sources:
                p_slot = table.intern(src)
                l_slot = local_table.intern(src)
                in_copies.append((p_slot, l_slot))
            br_steps = _compile_steps(br, local_table)
            out_copies: list[tuple[int, int]] = []
            prefix = name if node.is_named else f"{node.target}.{idx}"
            for tgt in br.targets:
                l_slot = local_table.intern(tgt)
                p_slot = table.intern(f"{prefix}.{tgt}")
                out_copies.append((l_slot, p_slot))
            branch_plans.append(
                _MultiViewBranchPlan(
                    name=name,
                    num_local_slots=len(local_table),
                    in_copies=tuple(in_copies),
                    steps=br_steps,
                    out_copies=tuple(out_copies),
                )
            )
        return (_MultiViewStep(node, tuple(branch_plans)),)

    if isinstance(node, RandomApply):
        inner_steps = _compile_steps(node.op, table)
        return (_RandomApplyStep(node, inner_steps, isinstance(node.op, Compose)),)

    if isinstance(node, RandomChoice):
        br_steps = tuple(_compile_steps(sub, table) for sub in node.ops)
        br_is_comp = tuple(isinstance(sub, Compose) for sub in node.ops)
        return (_RandomChoiceStep(node, br_steps, br_is_comp),)

    if isinstance(node, Op):
        in_slots = tuple(table.intern(s) for s in node.sources)
        out_slots = tuple(table.intern(t) for t in node.targets)
        extra_slots = tuple(table.intern(et) for et in node.extra_targets)
        interps = tuple(node.interpolation_for(s, i) for i, s in enumerate(node.sources))
        return (_OpStep(node, in_slots, out_slots, extra_slots, interps, node.ndim),)

    raise TypeError(f"Unsupported transform node in slot compiler: {type(node).__name__}")


def _build_nested_template(key_slots: Sequence[tuple[str, int]], list_prefixes: set[str] | None = None) -> _OutputNode:
    """Compile ``(key_path, slot_id)`` pairs into a static ``_OutputNode`` tree."""
    list_prefixes = list_prefixes or set()
    tree: dict[str, Any] = {}

    for key, slot in key_slots:
        segs = parse_path(key)
        cur = tree
        for seg in segs[:-1]:
            if seg not in cur or not isinstance(cur[seg], dict):
                cur[seg] = {}
            cur = cur[seg]
        cur[segs[-1]] = slot

    def _freeze(node: Any, path_prefix: str = "") -> _OutputNode:
        if isinstance(node, int):
            return _OutputNode(kind="slot", slot=node)
        if path_prefix in list_prefixes and node and all(k.isdigit() for k in node):
            max_i = max(int(k) for k in node)
            items = tuple(_freeze(node[str(j)], f"{path_prefix}.{j}") for j in range(max_i + 1))
            return _OutputNode(kind="list", items=items)
        entries = tuple((k, _freeze(v, f"{path_prefix}.{k}" if path_prefix else k)) for k, v in node.items())
        return _OutputNode(kind="dict", entries=entries)

    return _freeze(tree)


def _run_steps(
    steps: tuple[Any, ...],
    slots: list[Any],
    origins: list[np.ndarray | None] | None,
    params: Any,
    i: int,
    *,
    is_compose: bool = True,
) -> None:
    """Hot loop: executes compiled steps purely via integer slot indexing (ZERO dict lookups on sample data)."""
    if is_compose:
        param_iter = params
        ops_list = tuple(s.op for s in steps)
    else:
        param_iter = (params,)
        ops_list = ()

    for step_idx, (step, p) in enumerate(zip(steps, param_iter)):
        if isinstance(step, _OpStep):
            op = step.op
            first_val = None
            in_slots = step.in_slots
            out_slots = step.out_slots
            interps = step.interp_modes
            nd = p["_in"].shape[1] if "_in" in p else step.ndim
            for k in range(len(in_slots)):
                s_idx = in_slots[k]
                t_idx = out_slots[k]
                val = slots[s_idx]
                orig = None if origins is None else origins[s_idx]
                in_spatial = (
                    tuple(int(d) for d in val.shape[-nd:]) if (orig is not None and hasattr(val, "shape")) else ()
                )
                if is_compose and isinstance(op, ColorJitter) and op.contrast_pivot == "view":
                    cm = _sparse_contrast_mask(
                        ops_list,
                        params,
                        step_idx,
                        op.targets[k],
                        (int(val.shape[-2]), int(val.shape[-1])),
                        device=val.device,
                        sample_idx=i,
                    )
                    res = op.apply(val, p, i, origin=orig, interpolation=interps[k], contrast_mask=cm)
                else:
                    res = op.apply(val, p, i, origin=orig, interpolation=interps[k])
                if first_val is None:
                    first_val = val
                slots[t_idx] = res
                if origins is not None:
                    origins[t_idx] = op.out_origin(p, i, orig, in_spatial) if orig is not None else None
            if step.extra_out_slots:
                extras = op.extra_outputs(p, i, first_val)
                for ek_idx in range(len(step.extra_out_slots)):
                    slots[step.extra_out_slots[ek_idx]] = extras[ek_idx]

        elif isinstance(step, _RandomApplyStep):
            if p["apply"][i]:
                _run_steps(step.inner_steps, slots, origins, p["inner"], i, is_compose=step.inner_is_compose)

        elif isinstance(step, _RandomChoiceStep):
            k = int(p["choice"][i])
            _run_steps(
                step.branch_steps[k],
                slots,
                origins,
                p["inner"][k],
                i,
                is_compose=step.branch_is_compose[k],
            )

        elif isinstance(step, _MultiViewStep):
            branch_params = p["branches"]
            for b_idx in range(len(step.branches)):
                bp = step.branches[b_idx]
                local_slots: list[Any] = [None] * bp.num_local_slots
                local_origins: list[np.ndarray | None] | None = (
                    [None] * bp.num_local_slots if origins is not None else None
                )
                for p_slot, l_slot in bp.in_copies:
                    local_slots[l_slot] = slots[p_slot]
                    if local_origins is not None and origins is not None:
                        local_origins[l_slot] = origins[p_slot]
                _run_steps(bp.steps, local_slots, local_origins, branch_params[b_idx], i, is_compose=True)
                for l_slot, p_slot in bp.out_copies:
                    slots[p_slot] = local_slots[l_slot]


def _run_steps_batch(
    steps: tuple[Any, ...],
    slots: list[Any],
    params: Any,
    batch_size: int,
    *,
    is_compose: bool = True,
) -> None:
    """Vectorized batch hot loop: runs compiled steps on batched CPU/GPU tensors using integer slots only."""
    param_iter = params if is_compose else (params,)
    ops_list = tuple(s.op for s in steps) if is_compose else ()

    for step_idx, (step, p) in enumerate(zip(steps, param_iter)):
        if isinstance(step, _OpStep):
            op = step.op
            first_val = None
            in_slots = step.in_slots
            out_slots = step.out_slots
            interps = step.interp_modes
            for k in range(len(in_slots)):
                s_idx = in_slots[k]
                t_idx = out_slots[k]
                val = slots[s_idx]
                if is_compose and isinstance(op, ColorJitter) and op.contrast_pivot == "view":
                    cm = _sparse_contrast_mask(
                        ops_list,
                        params,
                        step_idx,
                        op.targets[k],
                        (int(val.shape[-2]), int(val.shape[-1])),
                        device=val.device,
                        sample_idx=None,
                    )
                    res = op.apply_batch_tensor(val, p, interpolation=interps[k], contrast_mask=cm)
                else:
                    res = op.apply_batch_tensor(val, p, interpolation=interps[k])
                if first_val is None:
                    first_val = val
                slots[t_idx] = res
            if step.extra_out_slots:
                extras = op.extra_outputs_batch(p, first_val)
                for ek_idx in range(len(step.extra_out_slots)):
                    slots[step.extra_out_slots[ek_idx]] = extras[ek_idx]

        elif isinstance(step, _RandomApplyStep):
            mask = p["apply"]
            if not np.any(mask):
                continue
            if np.all(mask):
                _run_steps_batch(step.inner_steps, slots, p["inner"], batch_size, is_compose=step.inner_is_compose)
                continue
            cand = list(slots)
            _run_steps_batch(step.inner_steps, cand, p["inner"], batch_size, is_compose=step.inner_is_compose)
            import torch

            for idx in range(len(slots)):
                new_v, old_v = cand[idx], slots[idx]
                if new_v is old_v:
                    continue
                if isinstance(new_v, torch.Tensor) and isinstance(old_v, torch.Tensor) and new_v.shape == old_v.shape:
                    m_t = torch.as_tensor(mask, device=new_v.device, dtype=torch.bool).view(
                        batch_size, *([1] * (new_v.ndim - 1))
                    )
                    old_cast = old_v.to(dtype=new_v.dtype) if old_v.dtype != new_v.dtype else old_v
                    slots[idx] = torch.where(m_t, new_v, old_cast)
                else:
                    slots[idx] = new_v

        elif isinstance(step, _RandomChoiceStep):
            choice = p["choice"]
            cands = []
            for k in range(len(step.branch_steps)):
                c_slots = list(slots)
                _run_steps_batch(
                    step.branch_steps[k],
                    c_slots,
                    p["inner"][k],
                    batch_size,
                    is_compose=step.branch_is_compose[k],
                )
                cands.append(c_slots)
            import torch

            for idx in range(len(slots)):
                if all(c[idx] is slots[idx] for c in cands):
                    continue
                vals = [c[idx] for c in cands]
                first = vals[0]
                if isinstance(first, torch.Tensor) and all(
                    isinstance(v, torch.Tensor) and v.shape == first.shape for v in vals
                ):
                    res = first.clone()
                    for k, v in enumerate(vals):
                        sel = choice == k
                        if np.any(sel):
                            m_t = torch.as_tensor(sel, device=res.device, dtype=torch.bool).view(
                                batch_size, *([1] * (res.ndim - 1))
                            )
                            res = torch.where(m_t, v.to(dtype=res.dtype), res)
                    slots[idx] = res
                else:
                    slots[idx] = _stack_batch_outputs([vals[int(choice[i])][i] for i in range(batch_size)])

        elif isinstance(step, _MultiViewStep):
            branch_params = p["branches"]
            for b_idx in range(len(step.branches)):
                bp = step.branches[b_idx]
                local_slots: list[Any] = [None] * bp.num_local_slots
                for p_slot, l_slot in bp.in_copies:
                    local_slots[l_slot] = slots[p_slot]
                _run_steps_batch(bp.steps, local_slots, branch_params[b_idx], batch_size, is_compose=True)
                for l_slot, p_slot in bp.out_copies:
                    slots[p_slot] = local_slots[l_slot]


@dataclass(frozen=True)
class CompiledPipeline:
    """Slot-compiled transform pipeline with zero dict lookups in ``run_slots()``."""

    transform: Any
    slot_names: tuple[str, ...]
    # (pre-split path segments, slot_id) for reading external inputs once at ingress
    input_bindings: tuple[tuple[tuple[str, ...], int], ...]
    steps: tuple[Any, ...]
    root_is_compose: bool
    output_template: _OutputNode
    record_params: bool = False

    @property
    def num_slots(self) -> int:
        return len(self.slot_names)

    def slot_of(self, key: str) -> int:
        """Look up the integer slot id assigned to ``key`` at compile time."""
        return self.slot_names.index(key)

    def draw(self, rng: np.random.Generator, shapes: Any) -> Any:
        if isinstance(self.transform, Op) and isinstance(shapes, Mapping):
            arr = (
                shapes[self.transform.sources[0]]
                if self.transform.sources[0] in shapes
                else next(iter(shapes.values()))
            )
            p = self.transform.draw(rng, arr)
            if isinstance(p, dict) and "_in" not in p:
                p["_in"] = arr
            return p
        return self.transform.draw(rng, shapes)

    def regions(self, params: Any, *, source: str | None = None):
        if isinstance(self.transform, (Compose, MultiView)):
            return self.transform.regions(params, source=source)
        if isinstance(self.transform, (RandomApply, RandomChoice)):
            return self.transform.regions(params, None, params["_in"])
        from .regions import Regions

        in_s = params["_in"]
        out_s = np.asarray(self.transform.out_shape(params, in_s), dtype=np.int64)
        return self.transform.regions(params, Regions.full(out_s), in_s)

    def ingest(self, sample: Mapping[str, Any]) -> list[Any]:
        """Boundary step: copy input fields from a plain dict into a flat slot list."""
        slots: list[Any] = [None] * len(self.slot_names)
        for segs, slot_id in self.input_bindings:
            slots[slot_id] = get_segments(sample, segs)
        return slots

    def run_slots(
        self,
        slots: list[Any],
        params: Any,
        i: int,
        origins: list[np.ndarray | None] | None = None,
    ) -> list[Any]:
        """Hot loop: execute all compiled ops using ONLY integer slot indexing (zero dict lookups)."""
        work = list(slots)
        work_origins = None if origins is None else list(origins)
        _run_steps(self.steps, work, work_origins, params, i, is_compose=self.root_is_compose)
        return work

    def materialize(self, slots: list[Any], *, params_record: Any = None) -> dict[str, Any]:
        """Boundary step: construct a plain Python output dict from the static output template."""
        out: dict[str, Any] = self.output_template.build(slots)
        if params_record is not None:
            out["_params"] = params_record
        return out

    def execute_sample(
        self,
        sample: Mapping[str, Any],
        params: Any,
        i: int,
        origin: Any = None,
        *,
        record_params: bool | None = None,
    ) -> dict[str, Any]:
        """Run ingress -> zero-dict-lookup ``run_slots`` -> egress for one sample."""
        slots = self.ingest(sample)
        origins: list[np.ndarray | None] | None = None
        if origin is not None:
            origins = [None] * len(self.slot_names)
            if isinstance(origin, Mapping):
                for k, v in origin.items():
                    if k in self.slot_names:
                        origins[self.slot_names.index(k)] = None if v is None else np.asarray(v, dtype=np.int64)
            elif self.input_bindings:
                origins[self.input_bindings[0][1]] = np.asarray(origin, dtype=np.int64)
        out_slots = self.run_slots(slots, params, i, origins=origins)
        rec = self.record_params if record_params is None else bool(record_params)
        if rec:
            p_rec = _extract_params_tree(self.transform, params, i)
            if isinstance(self.transform, Op):
                p_rec = [p_rec]
        else:
            p_rec = None
        return self.materialize(out_slots, params_record=p_rec)

    def execute_slots_batch(
        self,
        batch_slots: Sequence[list[Any]],
        params: Any,
        origins: Sequence[list[np.ndarray | None]] | None = None,
    ) -> list[list[Any]]:
        """Batch hot loop: zero dict lookups and zero dict allocations across all samples."""
        return [
            self.run_slots(batch_slots[i], params, i, origins=None if origins is None else origins[i])
            for i in range(len(batch_slots))
        ]

    def execute_batch(
        self,
        xs: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        params: Any = None,
        origins: Any = None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> dict[str, Any]:
        """Execute a batch (sequence of sample dicts or dict of batched tensors) through compiled slots."""
        if isinstance(xs, Mapping):
            n = _batch_size_of(xs)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                shapes = _shapes_from_batch(self.transform, xs)
                params = self.draw(rng, shapes)
            samples = [{k: v[i] for k, v in xs.items()} for i in range(n)]
        else:
            samples = list(xs)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                per_shapes = [_shapes_from_sample(self.transform, s) for s in samples]
                shapes = {k: np.concatenate([ps[k] for ps in per_shapes], axis=0) for k in per_shapes[0]}
                params = self.draw(rng, shapes)
        items = [
            self.execute_sample(
                samples[i],
                params,
                i,
                origin=None if origins is None else origins[i],
                record_params=record_params,
            )
            for i in range(len(samples))
        ]
        return _stack_batch_outputs(items)

    def view_fast_selection(
        self,
        device: Any = "cpu",
        *,
        modality: str | None = None,
        reference: bool = False,
    ):
        """Statically resolve Site-2 ``FAST`` selection for this compiled pipeline."""
        from ..fast.views import select_view_fast

        return select_view_fast(self.transform, device=device, modality=modality, reference=reference)

    def _infer_modality_for_batch(self, batch: Mapping[str, Any]) -> str | None:
        from ..fast.jax.vol3d import match_vol3d_branch
        from ._paths import get_path, has_path

        raw = self.transform
        ops_to_check = raw.ops if isinstance(raw, Compose) else ((raw,) if isinstance(raw, Op) else ())
        if ops_to_check and match_vol3d_branch(ops_to_check) is not None:
            return "vol3d"
        if raw.sources and has_path(batch, raw.sources[0]):
            first_t = get_path(batch, raw.sources[0])
            if hasattr(first_t, "ndim"):
                if first_t.ndim == 5:
                    return "video"
                if first_t.ndim == 4:
                    return "img2d"
        return None

    def _unflat_patch_target_keys(self) -> set[str]:
        from .ops import PatchMask

        out: set[str] = set()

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
            elif isinstance(node, PatchMask) and not node.flatten:
                out.update(node.targets)

        _visit(self.transform)
        return out

    def _shapes_from_batch_any_layout(self, batch: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Infer ``(B, ndim)`` spatial shapes for both NCHW and NHWC batched tensors/arrays."""
        from ._paths import get_path, has_path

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

        _visit(self.transform)
        out: dict[str, np.ndarray] = {}
        for k, nd in ndim_by_key.items():
            val = get_path(batch, k)
            b = len(val)
            if hasattr(val, "shape") and len(val.shape) > nd:
                sh = val.shape
                if nd == 2 and len(sh) == 4 and sh[-1] in (1, 3, 4) and sh[1] not in (1, 3, 4):
                    sp = (int(sh[1]), int(sh[2]))
                elif nd == 2 and len(sh) == 5 and sh[-1] in (1, 3, 4) and sh[2] not in (1, 3, 4):
                    sp = (int(sh[2]), int(sh[3]))
                elif nd == 3 and len(sh) == 5 and sh[-1] <= 16 and sh[1] > 16:
                    sp = (int(sh[1]), int(sh[2]), int(sh[3]))
                else:
                    sp = tuple(int(d) for d in sh[-nd:])
                out[k] = np.broadcast_to(np.array(sp, dtype=np.int64), (b, nd)).copy()
            else:
                return _shapes_from_batch(self.transform, batch)
        return out

    def _to_torch_nchw_batch(self, batch: Mapping[str, Any], modality: str | None) -> dict[str, Any]:
        """Convert JAX/numpy arrays in ``batch`` into NCHW PyTorch tensors for reference fallback execution."""
        import torch

        from ..fast.jax._core import is_jax_array, to_numpy

        def _conv(node: Any) -> Any:
            if isinstance(node, Mapping):
                return {k: _conv(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_conv(x) for x in node]
            if is_jax_array(node) or isinstance(node, np.ndarray):
                arr = np.ascontiguousarray(to_numpy(node))
                t = torch.from_numpy(arr)
                if modality == "vol3d" and t.ndim == 5 and t.shape[-1] <= 16 and t.shape[1] > 16:
                    t = t.permute(0, 4, 1, 2, 3).contiguous()
                elif modality == "video" and t.ndim == 5 and t.shape[-1] in (1, 3, 4) and t.shape[2] not in (1, 3, 4):
                    t = t.permute(0, 1, 4, 2, 3).contiguous()
                elif modality != "vol3d" and t.ndim == 4 and t.shape[-1] in (1, 3, 4) and t.shape[1] not in (1, 3, 4):
                    t = t.permute(0, 3, 1, 2).contiguous()
                return t
            return node

        return _conv(batch)

    def apply_batch(
        self,
        batch: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        params: Any = None,
        origins: Any = None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
        reference: bool = False,
        backend: Literal["torch", "jax"] = "torch",
        layout: Literal["NCHW", "NHWC"] | None = None,
    ) -> dict[str, Any]:
        """Apply this compiled pipeline directly to a pre-loaded CPU, GPU, or JAX tensor batch dict (no disk decode).

        ``reference=True`` skips fused fast paths and never compiles custom callables
        (``Compose(..., compile_custom_ops=True)``). See ``_apply_batch`` for backend / layout semantics.
        """
        with custom_ops_reference(reference):
            return self._apply_batch(
                batch,
                params,
                origins,
                rng=rng,
                record_params=record_params,
                reference=reference,
                backend=backend,
                layout=layout,
            )

    def _apply_batch(
        self,
        batch: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        params: Any = None,
        origins: Any = None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
        reference: bool = False,
        backend: Literal["torch", "jax"] = "torch",
        layout: Literal["NCHW", "NHWC"] | None = None,
    ) -> dict[str, Any]:
        """Apply this compiled pipeline directly to a pre-loaded CPU, GPU, or JAX tensor batch dict (no disk decode).

        When ``backend="jax"``, lowers matched Site-2 fast paths into pure ``jax.jit`` + ``jax.vmap`` kernels
        returning ``jax.Array`` outputs in ``layout`` (default ``"NHWC"`` for JAX, ``"NCHW"`` for PyTorch).
        When ``reference=True`` or unmatched, runs the PyTorch reference path and converts outputs to ``jax.Array``
        in the requested layout.
        """
        from ..fast.jax._core import resolve_backend_layout

        eff_backend, eff_layout = resolve_backend_layout(backend, layout)
        if eff_backend == "jax":
            from ..fast.jax._core import require_jax

            require_jax()

        if (
            not isinstance(batch, Mapping)
            or origins is not None
            or not _is_batched_tensor_mapping(batch, self.transform.sources)
        ):
            if eff_backend == "jax":
                from ..fast.jax import convert_batch_to_jax_layout

                mod = self._infer_modality_for_batch(batch) if isinstance(batch, Mapping) else None
                work = self._to_torch_nchw_batch(batch, mod) if isinstance(batch, Mapping) else batch
                out = self.execute_batch(work, params, origins=origins, rng=rng, record_params=record_params)
                return convert_batch_to_jax_layout(
                    out, eff_layout, modality=mod, unflat_patch_keys=self._unflat_patch_target_keys()
                )
            return self.execute_batch(batch, params, origins=origins, rng=rng, record_params=record_params)

        n = _batch_size_of(batch)
        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            shapes = self._shapes_from_batch_any_layout(batch)
            params = self.draw(rng, shapes)

        rec = self.record_params if record_params is None else bool(record_params)
        mod = self._infer_modality_for_batch(batch)

        if eff_backend == "jax":
            if not reference and self.transform.sources:
                from ..fast.jax import execute_view_fast_jax_dict
                from ..fast.views import select_view_fast

                top_sel, branch_sels, view_plan = select_view_fast(
                    self.transform, device="jax", modality=mod, reference=False
                )
                can_dispatch = (
                    view_plan is not None
                    and view_plan.matched_all
                    and (
                        (top_sel is not None and top_sel.matched)
                        or (len(branch_sels) > 0 and all(bs.matched for _, bs in branch_sels))
                    )
                )
                if can_dispatch:
                    fast_out = execute_view_fast_jax_dict(
                        batch,
                        view_plan,
                        params,
                        layout=eff_layout,
                        reference=False,
                        keep_unused=getattr(self.transform, "keep_unused", True),
                    )
                    if fast_out is not None:
                        if rec:
                            p_rec = [_extract_params_tree(self.transform, params, i) for i in range(n)]
                            if isinstance(self.transform, Op):
                                p_rec = [[p] for p in p_rec]
                            fast_out["_params"] = p_rec
                        return fast_out

            from ..fast.jax import convert_batch_to_jax_layout

            torch_batch = self._to_torch_nchw_batch(batch, mod)
            torch_out = self.apply_batch(
                torch_batch,
                params,
                origins=origins,
                rng=rng,
                record_params=record_params,
                reference=True,
                backend="torch",
                layout="NCHW",
            )
            return convert_batch_to_jax_layout(
                torch_out,
                eff_layout,
                modality=mod,
                unflat_patch_keys=self._unflat_patch_target_keys(),
            )

        if not reference and self.transform.sources:
            from ..fast.views import execute_view_fast_dict, select_view_fast
            from ._paths import get_path

            first_t = get_path(batch, self.transform.sources[0])
            if hasattr(first_t, "ndim") and hasattr(first_t, "device"):
                t_mod = "video" if first_t.ndim == 5 else ("img2d" if first_t.ndim == 4 else None)
                if t_mod is not None:
                    dev_str = str(first_t.device)
                    top_sel, branch_sels, view_plan = select_view_fast(
                        self.transform, device=dev_str, modality=t_mod, reference=False
                    )
                    can_dispatch = (
                        view_plan is not None
                        and view_plan.matched_all
                        and (
                            (top_sel is not None and top_sel.matched)
                            or (len(branch_sels) > 0 and all(bs.matched for _, bs in branch_sels))
                        )
                    )
                    if can_dispatch:
                        fast_out = execute_view_fast_dict(
                            batch,
                            view_plan,
                            params,
                            device=dev_str,
                            reference=False,
                            keep_unused=getattr(self.transform, "keep_unused", True),
                        )
                        if fast_out is not None:
                            if rec:
                                p_rec = [_extract_params_tree(self.transform, params, i) for i in range(n)]
                                if isinstance(self.transform, Op):
                                    p_rec = [[p] for p in p_rec]
                                fast_out["_params"] = p_rec
                            return self._apply_torch_layout(fast_out, eff_layout, t_mod)

        slots = self.ingest(batch)
        _run_steps_batch(self.steps, slots, params, n, is_compose=self.root_is_compose)

        if rec:
            p_rec = [_extract_params_tree(self.transform, params, i) for i in range(n)]
            if isinstance(self.transform, Op):
                p_rec = [[p] for p in p_rec]
        else:
            p_rec = None
        out = self.materialize(slots, params_record=p_rec)

        # Preserve extra passthrough keys not bound at compile time (unless MultiView drops unused keys).
        keep_unused = getattr(self.transform, "keep_unused", True)
        if keep_unused:
            consumed_roots = {s.split(".", 1)[0] for s in self.transform.sources}
            is_mv = isinstance(self.transform, MultiView) or (
                isinstance(self.transform, Compose) and any(isinstance(sub, MultiView) for sub in self.transform.ops)
            )
            for k, v in batch.items():
                if k in out or k == "_params":
                    continue
                if is_mv and k in consumed_roots:
                    continue
                out[k] = v
        return self._apply_torch_layout(out, eff_layout, mod)

    def _apply_torch_layout(self, batch: dict[str, Any], layout: str, modality: str | None) -> dict[str, Any]:
        if layout == "NCHW" or modality in ("audio", "ts1d", "text"):
            return batch
        import torch

        unflat = self._unflat_patch_target_keys()

        def _tx(node: Any, key_name: str | None = None) -> Any:
            if isinstance(node, Mapping):
                return {k: (v if k == "_params" else _tx(v, k)) for k, v in node.items()}
            if isinstance(node, list):
                return [_tx(item, key_name) for item in node]
            if isinstance(node, torch.Tensor):
                if key_name in unflat:
                    if node.ndim == 5:
                        return node.permute(0, 1, 3, 4, 2)
                    if node.ndim == 6:
                        return node.permute(0, 1, 2, 4, 5, 3)
                elif modality == "vol3d" and node.ndim == 5:
                    return node.permute(0, 2, 3, 4, 1)
                elif modality == "video" and node.ndim == 5:
                    return node.permute(0, 1, 3, 4, 2)
                elif node.ndim == 4:
                    return node.permute(0, 2, 3, 1)
            return node

        return _tx(batch)

    def __call__(
        self,
        sample: Mapping[str, Any],
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> dict[str, Any]:
        rng = np.random.default_rng() if rng is None else rng
        shapes = _shapes_from_sample(self.transform, sample)
        params = self.draw(rng, shapes)
        return self.execute_sample(sample, params, 0, record_params=record_params)

    def explain(self, *, input_shape: Sequence[int] | None = None, emit_warnings: bool = True):
        from .explain import explain

        return explain(self.transform, input_shape=input_shape, emit_warnings=emit_warnings)


def compile_pipeline(
    transform: Any,
    *,
    input_keys: Sequence[str] | None = None,
    record_params: bool | None = None,
    warn_fusion_breaks: bool = True,
) -> CompiledPipeline:
    """Compile a transform tree once into integer tensor slots and a static output template."""
    node = _coerce_op(transform)
    if warn_fusion_breaks:
        from .explain import emit_fusion_break_warnings

        emit_fusion_break_warnings(node)

    table = _SlotTable()
    req_inputs: list[str] = []
    seen_in: set[str] = set()
    for k in (*(input_keys or ()), *node.sources):
        if k not in seen_in:
            table.intern(k)
            req_inputs.append(k)
            seen_in.add(k)

    steps = _compile_steps(node, table)

    # Determine output keys and list-style MultiView prefixes for static egress template.
    list_prefixes: set[str] = set()
    mv_consumed_roots: set[str] = set()

    def _collect_mv_metadata(cur: Any) -> None:
        if isinstance(cur, MultiView):
            if not cur.is_named:
                list_prefixes.add(cur.target)
            for s in cur.sources:
                mv_consumed_roots.add(s.split(".", 1)[0])
        elif isinstance(cur, Compose):
            for sub in cur.ops:
                _collect_mv_metadata(sub)

    _collect_mv_metadata(node)

    # Also detect list-style dotted paths in input_keys (e.g. "views.0.image") only if MultiView uses them;
    # otherwise dotted paths materialize as clean nested dicts.
    out_key_slots: list[tuple[str, int]] = []
    seen_out: set[str] = set()

    # Keep unused passthrough input keys (e.g. "label") unless consumed by MultiView fanout.
    for k in req_inputs:
        root_k = k.split(".", 1)[0]
        if mv_consumed_roots and root_k in mv_consumed_roots and isinstance(node, MultiView):
            continue
        if (
            isinstance(node, Compose)
            and any(isinstance(sub, MultiView) for sub in node.ops)
            and root_k in mv_consumed_roots
        ):
            continue
        out_key_slots.append((k, table.intern(k)))
        seen_out.add(k)

    for k in table.names:
        if k in seen_out:
            continue
        root_k = k.split(".", 1)[0]
        if mv_consumed_roots and root_k in mv_consumed_roots and k in req_inputs:
            continue
        out_key_slots.append((k, table.intern(k)))
        seen_out.add(k)

    # Filter out intermediate non-target source keys if MultiView replaced them.
    if isinstance(node, MultiView) and not node.keep_unused:
        allowed_prefixes = set(node.names) if node.is_named else {node.target}
        out_key_slots = [(k, s) for k, s in out_key_slots if k.split(".", 1)[0] in allowed_prefixes]

    template = _build_nested_template(out_key_slots, list_prefixes=list_prefixes)
    bindings = tuple((parse_path(k), table.intern(k)) for k in req_inputs)
    rec = getattr(node, "record_params", False) if record_params is None else bool(record_params)

    return CompiledPipeline(
        transform=node,
        slot_names=table.names,
        input_bindings=bindings,
        steps=steps,
        root_is_compose=isinstance(node, Compose),
        output_template=template,
        record_params=rec,
    )
