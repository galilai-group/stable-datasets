In-place materialize
====================

The old ``ds.reencode(...)`` entry point is ``ds.materialize(..., inplace=True)``. It rewrites the current Lance store
one fragment at a time so the disk never holds two full copies.

.. code-block:: python

    from stable_datasets import ResizedImageStorage

    fast = ds.materialize(storage=ResizedImageStorage(max_side=256), inplace=True)
    sibling = ds.materialize(storage=ResizedImageStorage(max_side=256), inplace=True, into="/scratch/sibling")
    fast = ds.materialize({"image": {"quality": 85}}, inplace=True, free_source=True)

``into=`` writes a sibling store; ``free_source=True`` deletes each source fragment after it is converted. Schema-changing
options still belong in a new store via ``materialize(..., path=...)``.

See :doc:`materialize`.