Preemption-safe resume
======================

``PlanLoader`` (what ``ds.loader(...)`` returns) resumes a preempted epoch **exactly**: the batches after a restart equal,
bit for bit, the batches the uninterrupted run would have produced, even when the job restarts with a different number of
DataLoader workers, a different ``batch_size`` or a different number of GPUs.

.. code-block:: python

    loader = ds.loader(256, transforms=tf, shuffle=True, seed=0, workers=4,
                       rank=rank, world_size=world_size)
    if ckpt is not None:
        loader.load_state_dict(ckpt["loader"])      # continue the epoch where the consumer stopped
    for epoch in range(start_epoch, epochs):
        loader.set_epoch(epoch)                      # a no-op for the restored epoch, a fresh epoch otherwise
        for batch in loader:
            step(batch)
            if should_checkpoint():
                save({"loader": loader.state_dict(), ...})

``state_dict()`` is a plain dict (``version``, ``epoch``, ``samples_consumed``, ``seed``, ``world_size``, ``rank``,
``batch_size``, ``num_samples``, ...), safe for JSON and pickle, and fits PyTorch Lightning's
``DataModule.state_dict()`` / ``load_state_dict()``.

What is counted
---------------

``samples_consumed`` counts samples **yielded to the caller**. Batches that DataLoader workers or the CUDA prefetch
stream have already built but the iterator has not returned yet are never counted, so a checkpoint taken inside the
training step never skips them.

How the resume stays exact
--------------------------

* The sampling order is the deterministic ``(seed, epoch)`` permutation of ``EpochSampler``.  ``samples_consumed`` is a
  global position in it (all ranks together). On resume the loader jumps straight to that position
  (``EpochSampler.epoch_rows(n, cursor)``): skipped samples are never read, iterated or decoded. The remaining
  permutation is dealt round-robin to the *current* ranks, so ``world_size`` and ``batch_size`` may change and the ranks
  together still cover every remaining sample exactly once (with ``drop_last=True``, minus the ragged tail that does not
  fill every rank).
* Transform randomness is stateless and per sample: a sample's parameters are drawn from a generator keyed on
  ``(seed, epoch, sample_pos)`` where ``sample_pos`` is the sample's position in the epoch permutation. It does not depend
  on ``num_workers``, ``batch_size``, ``world_size`` or the resume point, on the dataset path and on the planner / ``FAST``
  path alike. Drawing per sample costs about 60 microseconds per sample for a typical four-op pipeline.
* Samplers that draw with replacement (``Uniform``, ``Weighted``, ``ClassBalanced``) key a sample on
  ``batch_index * batch_size + i`` and resume at a batch boundary.

``set_epoch`` and epoch rollover
--------------------------------

After ``load_state_dict`` restored a mid-epoch state for epoch ``e``, ``set_epoch(e)`` keeps ``samples_consumed``;
``set_epoch(other)`` starts ``other`` from zero. Once the resumed epoch has run to its end, the next ``iter()`` starts
epoch ``e + 1`` from zero. A state saved after an epoch finished (``samples_consumed == num_samples``) resumes in the next
epoch.

Limits
------

* ``seed``, the sampler's seed, ``num_samples`` and ``shuffle`` must match the saved state (``ValueError`` otherwise).
* Ranks must advance in lockstep (the usual DDP case); every rank then reports the same ``samples_consumed``.
* Plain Python callables inside ``transforms`` that draw from global ``random`` / ``numpy`` / ``torch`` state are not
  reseeded per sample; only native ops are replayed bit-for-bit.
* ``len(loader)`` after ``load_state_dict`` is the number of batches left in the resumed epoch.
