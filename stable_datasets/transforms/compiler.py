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
from typing import Any

import numpy as np

from ._paths import get_segments, parse_path
from .combinators import (
    Compose,
    MultiView,
    RandomApply,
    RandomChoice,
    _coerce_op,
    _extract_params_tree,
    _shapes_from_sample,
    _stack_batch_outputs,
)
from .ops import Op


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
    else:
        param_iter = (params,)

    for step, p in zip(steps, param_iter):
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
        return self.transform.draw(rng, shapes)

    def regions(self, params: Any, *, source: str | None = None):
        if isinstance(self.transform, (Compose, MultiView)):
            return self.transform.regions(params, source=source)
        return self.transform.regions(params, None, params["_in"])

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
        params: Any,
        origins: Any = None,
        *,
        record_params: bool | None = None,
    ) -> dict[str, Any]:
        """Execute a batch (sequence of sample dicts or dict of batched tensors) through compiled slots."""
        if isinstance(xs, Mapping):
            n = len(next(iter(xs.values())))
            samples = [{k: v[i] for k, v in xs.items()} for i in range(n)]
        else:
            samples = list(xs)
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

    def __call__(
        self,
        sample: Mapping[str, Any],
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> dict[str, Any]:
        rng = np.random.default_rng() if rng is None else rng
        shapes = _shapes_from_sample(self.transform, sample)
        params = self.transform.draw(rng, shapes)
        if isinstance(params, dict) and "_in" not in params:
            params["_in"] = next(iter(shapes.values()))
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
        from .explain import explain

        explain(node, emit_warnings=True)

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
