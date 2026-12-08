Re-encode: change a store's encoding without a second copy
==========================================================

``ds.materialize(path, ...)`` (see :doc:`materialize`) writes a *new* store next to its source, so for the whole
conversion the disk holds both. ``ds.reencode(...)`` works one Lance fragment at a time instead: the store never grows
by more than about one fragment, so a 2 TB image store can be turned into restart-coded JPEGs on a disk that has 2.1 TB.

.. code-block:: python

    ds = load_dataset(MyImages, split="train")      # a store of ordinary JPEGs

    fast = ds.reencode(max_side=256)                # in place: each fragment replaced by a restart-coded 256 px one
    fast = ds.reencode(image={"quality": 85})       # one dict per column, as in materialize

    tokens = docs.reencode(into="/scratch/tok", tokenizer=tok)                       # schema change: a sibling store
    tokens = docs.reencode(into="/scratch/tok", tokenizer=tok, free_source=True)     # ... on a disk too small for both

Options are those of ``materialize`` (the codec's ``prepare``: ``max_side``, ``quality``, ``restart_interval``, ...).
``examples/reencode.py`` runs all of it offline on synthetic data.

``reencode`` or ``materialize``?
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - You want
     - Use
   * - the source kept, and a task copy next to it (also: no download when the data is not cached yet)
     - ``ds.materialize(path, ...)``
   * - a store that loads faster (restart-coded JPEG, a smaller size), on a tight disk
     - ``ds.reencode(...)``, in place
   * - a changed schema (text to token ids, windowed series), on a tight disk
     - ``ds.reencode(into=path, ...)``; ``free_source=True`` when very tight
   * - a video store, or a layout that is not Lance rows
     - ``ds.materialize(...)`` (``reencode`` raises ``NotImplementedError``)

``reencode`` changes a store that already exists on disk; it never downloads. It does not touch the canonical lossless
rule of ``load_dataset``: a cache that was re-encoded in place is no longer the canonical one, a warning says so when
there is no ``materialize.json`` yet, and a later plain ``load_dataset`` refuses it (its schema fingerprint no longer
matches) instead of returning lossy data. Use ``into=`` to keep the canonical cache.

In place
--------

For each fragment of the store, in order:

1. the fragment's rows are read, ``codec.prepare`` runs over them (``workers=`` converter threads) and the result is
   written as a new fragment file;
2. one Lance ``Rewrite`` transaction swaps the new fragment for the old: the manifest commit is the only moment
   anything changes, so a reader sees the old fragment or the new one;
3. ``_metadata.json`` is pointed at the new version and ``cleanup_old_versions`` deletes the old fragment's file.

Peak disk use is the store plus the one new fragment (less when the new one is smaller, as it is for reductions). Lance
owns atomicity and crash safety: there is no journal and no lock-step state of ours. The only progress record is a table
metadata entry in the Lance manifest: the fragments that existed when the run started are the ones still to do.

* **A crash leaves a readable store.** Kill the process anywhere (before the commit, between commit and metadata, between
  metadata and cleanup): the store opens, with the fragments done so far re-encoded and the rest as they were. Call
  ``reencode`` again with the same options and it converts only the remaining fragments; other options raise
  ``ValueError`` until the run is finished. Until then the rows are in a rotated order (a ``Rewrite`` puts the new
  fragment last); the original order is back after the last fragment. Files of a half-written fragment are removed by the
  next run's cleanup.
* **The result is the same schema.** An ``Image`` stays an image; the store is now ``resized-images`` (the layout the
  planner loads with partial-MCU decoding). Options that change the Arrow schema (``tokenizer=`` makes ``Tokens``, a
  series ``window=``) raise ``ValueError`` pointing at ``into=``. A video prep makes a ``VideoStorage`` store, which is
  not Lance rows: use ``materialize``.
* **Provenance.** ``materialize.json`` records the options (``"in_place": true``), the previous options in its
  ``chain``, so a second ``reencode`` or ``materialize`` that would upscale or encode a JPEG lossily twice warns as
  chained ``materialize`` calls do. The same options on a store that already has them do nothing.
* **Errors.** ``on_error="raise"`` stops at the first corrupt item and leaves the store as described above.
  ``"skip"`` and ``"quarantine"`` drop the rows that cannot be re-encoded (a fragment may become smaller, or vanish);
  ``"quarantine"`` appends them to the store's ``quarantine.jsonl`` with the row numbers the store had when the run
  began; ``max_corrupt_ratio`` stops a run that drops too many (see :doc:`materialize`).
* **Loaders and caches.** The planner's ``RecordIndex`` over an image column, derived from the store, is deleted by
  ``reencode`` before it starts and when it ends, and the next ``ds.loader(...)`` rebuilds it for the new bytes (a store
  whose column is plain binary rather than a blob column also has a full packed copy, ``_pack.<column>.<id>.bin``, deleted
  and rebuilt the same way). Datasets and loaders opened on the old
  version must be opened again (the returned dataset is the new one); old versions are deleted as the run goes, so a
  store with tagged Lance versions raises ``ValueError`` before anything changes (they would keep the files).

Into a sibling store
--------------------

``into=path`` converts any row store into a new one, whatever the schema, one source fragment at a time:

1. each source fragment is converted and appended to ``<path>.tmp`` in one Lance commit whose transaction properties name
   the source fragment;
2. an interrupted run is called again with the same arguments: the fragments already in ``<path>.tmp`` are read from those
   properties and skipped, so finished work is never redone (a ``.tmp`` of other options is started over);
3. when every fragment is in, ``materialize.json`` is written and ``<path>.tmp`` is renamed to ``<path>``, as
   ``materialize`` does. An existing ``<path>`` with matching options is reused, a different one raises unless
   ``overwrite=True``.

``free_source=True`` also deletes each source fragment (a Lance ``Delete`` of the whole fragment, then cleanup) once its
rows are in the sibling, so the two stores together stay near the larger of the two plus a few fragments. The source is
left empty, and a rerun after a crash continues from the part that is left. Do not use it on the only copy of data that
cannot be downloaded again.

``reencode`` on a ``StableDatasetDict`` re-encodes every split (``into/<split>`` for a sibling store).
