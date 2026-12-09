Materialize: a lossy copy for one task
======================================

``load_dataset`` always gives the canonical dataset: lossless, downloaded once, the same for every task. A task that
wants smaller images, 16 kHz audio or filtered, windowed series asks for a *materialized* copy instead. It is made
once, stored on its own, and reused; the canonical cache is never changed.

.. code-block:: python

    from stable_datasets import load_dataset, ResizedImageStorage
    from stable_datasets.images import CIFAR10

    ds = load_dataset(CIFAR10, split="train")                                   # canonical
    fast = ds.materialize("/scratch/cifar-128", max_side=128)                   # a 128 px copy
    fast = ds.materialize("/scratch/cifar-128", storage=ResizedImageStorage(max_side=128))  # the same, as a layout

``ds.materialize(path, **options)`` also takes ``storage=`` (a whole layout, such as ``VolumeStorage(chunk=32)``). A
dataset that is not built yet is converted straight from the download, so no canonical copy is written first. To let a
loader's pipeline pick the layout instead, see :doc:`auto_materialize` (``ds.loader(..., materialize="separate")`` or
``loader.materialize("separate")``). ``storage=`` on a dataset builder is for canonical layouts (``VideoStorage``,
``VolumeStorage``, ``TileStorage``); ``ResizedImageStorage`` is lossy and is refused there.

Options are the fields of the codec's prep (``codec.prepare(raw, **opts)``): a bad option fails before any download.

=========  =============================================================================================
Feature    Options
=========  =============================================================================================
Image      ``max_side`` or ``max_size``, ``quality``, ``restart_interval`` (never enlarges)
Audio      ``sample_rate``, ``mono``, ``dtype`` (``float32``, ``float64``, ``int16``), ``source_rate``
Series     ``lowpass``, ``highpass`` (with ``fs``), ``order``, ``window``, ``stride``, ``dtype``
Text       ``tokenizer`` (callable, object with ``encode`` or Hugging Face name), ``max_tokens``, ``add_eos``
Video      ``codec`` (``h264`` or ``jpeg``), ``preset``, ``fps``, ``short_edge``, ``keyint``, ``crf``, ``profile``, ``quality``, ``canvas``
=========  =============================================================================================

With one media column the options are flat. With several, name the column:
``ds.materialize(left={"max_side": 64}, right={"max_side": 32})``.

Lookup
------

1. ``path`` holds a store whose ``materialize.json`` matches the source and options: it is opened. A different
   source or options raise ``ValueError`` unless ``overwrite=True``. (``path=None`` picks a directory next to the
   canonical cache; on a ``StableDatasetDict`` ``path`` holds one directory per split.)
2. The canonical cache is on disk: the copy is converted from it, with no download.
3. Otherwise the download, the conversion and the write are one streaming pass (the canonical dataset is not
   written, and no intermediate files are kept). ``workers=`` sets the converter threads (default: up to 8).

A store is written to ``<path>.tmp`` and renamed when complete, so an interrupted run leaves nothing half written.

The JPEG header fast pass
-------------------------

An image that already is what the options ask for is never decoded. ``ImagePrep`` reads the JPEG's marker segments
(frame header, restart interval, EXIF orientation, closing marker; a few microseconds, no pixel work) and picks one of
three outcomes:

=============== ==============================================================================================
``passthrough`` baseline 8-bit RGB / YCbCr, upright, fits ``max_side`` / ``max_size``, no ``quality`` asked, and
                already coded with the asked ``restart_interval``: the stored bytes are kept as they are.
``recode``      the same, with another restart interval: restart markers are rewritten bit for bit, the pixels
                are untouched.
``decoded``     everything else: progressive, CMYK or grayscale, too large, an EXIF orientation that rotates the
                pixels (it is applied), ``quality`` set, or not a JPEG. Decoded, resized, encoded as RGB.
=============== ==============================================================================================

``stable_datasets.codecs.image_prep_stats()`` returns the counts of the three outcomes in this process
(``reset_image_prep_stats()`` zeroes them). The entropy-coded scan is not read on the fast pass, so a scan that is
corrupt in the middle is not seen there (a truncated file is: it has no closing marker and is decoded, which fails);
``on_error`` below screens for that.

Bad items: ``on_error`` and the quarantine
------------------------------------------

Real-world data has a few bad items. ``on_error`` says what an item that fails does, in ``load_dataset(...)``
(a build) and in ``ds.materialize(...)``:

``"raise"`` (default)
    The first failure aborts the run.
``"skip"``
    The item is dropped and counted; a warning says how many.
``"quarantine"``
    The item is dropped and recorded in ``quarantine.jsonl`` in the dataset directory (the canonical cache, or the
    materialized store), one JSON object per line: ``key`` (the example key), ``row`` (position in the stream),
    ``column``, ``stage`` (``build`` / ``materialize``), ``category``, ``error`` (the exception class), ``message``,
    ``source`` (a path, or a ``.source`` the value carries), ``example`` (the plain columns, such as the label),
    ``attempts`` and ``time`` (UTC). A run with no failures leaves no file.

Each failure is classified. ``retryable`` means another attempt can work: HTTP 429 and 5xx, timeouts, connection
resets, transient I/O such as a stale NFS handle. ``permanent`` means it will fail again: corrupt or truncated image
bytes, a format nothing reads, a schema error. ``max_corrupt_ratio=0.02`` stops the run with ``CorruptRatioExceeded``
when more than 2% of the items failed, judged once 32 items have been seen and again at the end of the stream (the
build stops before it commits, so no half-built cache is left).

.. code-block:: python

    ds = load_dataset(Scrape, split="train", on_error="quarantine", max_corrupt_ratio=0.02)
    ds.quarantine_report()
    # quarantine: 31 items (9 retryable, 22 permanent); top errors: UnidentifiedImageError x14, ...; file: .../quarantine.jsonl
    ds = ds.retry_quarantined()          # a new dataset with the recovered rows appended; the sidecar keeps the rest
    ds = ds.retry_quarantined(fetch=lambda entry: {**entry["example"], "image": download(entry["source"])})

``quarantine_report(top=5)`` returns a ``QuarantineReport`` (``total``, ``retryable``, ``permanent``, ``reasons``,
``path``). ``retry_quarantined(fetch=None)`` retries the ``retryable`` entries: ``fetch(entry)`` returns the full
example (or None to leave the entry), and without it an entry is retried from its ``source`` file path. The examples
that work are screened and (in a materialized store) prepared like the first time, and appended; the ones that fail
again stay with ``attempts`` raised and the new error. Recovered rows come last, so row order is not kept. It works on
row stores (the canonical cache and ``ResizedImageStorage``), on the whole dataset.

What is guarded: a build screens every ``Image`` column (bytes, a path, an array, or a zero-argument callable that
fetches the image, so a transient fetch error fails that item and not the whole stream) and checks the bytes without
decoding them (a JPEG's header and closing marker, any other format with Pillow's ``verify``); with ``"raise"`` nothing
is checked beyond what a build always did. ``materialize`` guards every column's prep. An error raised by the
builder's own ``_iter_examples`` ends that generator, so it still aborts the build, and a video store is written in one
pass, so ``on_error`` is refused for it. ``stable_datasets.core.quarantine.ErrorPolicy`` is the mechanism itself, for
streaming ingest.

Chaining and provenance
-----------------------

A materialized dataset can be materialized again; ``materialize.json`` records the source, the options and the earlier
options. A ``MaterializeWarning`` says when a step would ask for more pixels than the copy has (nothing is
upscaled) or encode a JPEG a second time. Materialize from the canonical dataset to compress once.

``ResizedImageStorage``
-----------------------

Image columns are stored as restart-coded JPEG: a restart marker after every MCU, so any MCU decodes alone. The
store is an ordinary row store (``ds[i]`` works), and ``ds.loader(...)`` reads it through the planner, so the ``FAST``
the decode stage (partial-MCU, CPU or CUDA) and the fused view stage apply:

.. code-block:: python

    loader = fast.loader(256, transforms=Compose(RandomResizedCrop(112), Flip(), Normalize()),
                         shuffle=True, workers=4, device="cuda")

The image column is a Lance blob column, so the planner addresses each image by its byte offset in the store's own data
files, with a per-node memory-mapped index (built by the first ``loader`` call): the store takes the image bytes once on
disk.
Changing a store that is already on disk, without room for a second copy of it, is :doc:`reencode`.
