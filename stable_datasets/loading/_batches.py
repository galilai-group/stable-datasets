"""The torch IterableDatasets behind PlanLoader (in a dedicated module so spawned workers import them cleanly)."""

import torch

from .engine import build_batch, build_dataset_batch


class PlanBatches(torch.utils.data.IterableDataset):
    """Batches start, start + 1, ... (to stop), dealt round-robin to workers so they arrive in order."""

    def __init__(
        self,
        planner,
        source,
        batch_size,
        seed,
        epoch,
        start,
        stop,
        key,
        reference=False,
        drop_last=False,
        pad_value=0,
        device="cpu",
    ):
        self.planner, self.source, self.batch_size = planner, source, batch_size
        self.seed, self.epoch, self.start, self.stop, self.key = seed, epoch, start, stop, key
        self.reference, self.drop_last, self.pad_value, self.device = reference, drop_last, pad_value, device

    def __iter__(self):
        from .engine import _infer_loader_modality, _select_site1_decode, _select_site2_view

        decode_fast = _select_site1_decode(self.planner, self.device, self.reference)
        mod = _infer_loader_modality(self.planner, None, self.planner.chain)
        view_fast, _, view_plan = _select_site2_view(self.planner.chain, self.device, self.reference, modality=mod)

        info = torch.utils.data.get_worker_info()
        wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
        b = self.start + wid
        while self.stop is None or b < self.stop:
            yield build_batch(
                self.planner,
                self.source,
                self.batch_size,
                self.seed,
                b,
                self.key,
                epoch=self.epoch,
                reference=self.reference,
                drop_last=self.drop_last,
                pad_value=self.pad_value,
                device=self.device,
                decode_fast=decode_fast,
                view_fast=view_fast,
                view_plan=view_plan,
            )
            b += nw


class DatasetPlanBatches(torch.utils.data.IterableDataset):
    """Dataset-backed batches dealt round-robin to spawned workers, preserving exact worker-count invariance."""

    def __init__(self, spec, start, stop):
        self.spec = spec
        self.start = start
        self.stop = stop

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
        b = self.start + wid
        while self.stop is None or b < self.stop:
            yield build_dataset_batch(self.spec, b)
            b += nw
