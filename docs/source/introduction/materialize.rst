Materialize: a lossy copy for one task
======================================

``load_dataset`` always gives the canonical dataset: lossless, downloaded once, the same for every task. A task that
wants smaller images, 16 kHz audio or filtered, windowed series asks for a *materialized* copy instead. It is made
once, stored on its own, and reused; the canonical cache is never changed.

.. code-block:: python

    from stable_datasets import load_dataset, ResizedImageStorage
    from stable_datasets.images import CIFAR10

    ds = load_dataset(CIFAR10, split="train")                                   # canonical
    fast = load_dataset(CIFAR10, split="train", materialize={"max_side": 128})  # a 128 px copy
    fast = ds.materialize("/scratch/cifar-128", max_side=128)                   # the same, from a loaded dataset
    fast = CIFAR10(split="train", storage=ResizedImageStorage(max_side=128))    # the same, spelled as a layout

Options are the fields of the codec's prep (``codec.prepare(raw, **opts)``): a bad option fails before any download.

=========  =============================================================================================
Feature    Options
=========  =============================================================================================
Image      ``max_side`` or ``max_size``, ``quality``, ``restart_interval`` (never enlarges)
Audio      ``sample_rate``, ``mono``, ``dtype`` (``float32``, ``float64``, ``int16``), ``source_rate``
Series     ``lowpass``, ``highpass`` (with ``fs``), ``order``, ``window``, ``stride``, ``dtype``
Text       ``tokenizer`` (callable, object with ``encode`` or Hugging Face name), ``max_tokens``, ``add_eos``
Video      ``format``, ``fps``, ``short_edge``, ``keyint``, ``crf``, ``quality``
=========  =============================================================================================

With one media column the options are flat. With several, name the column:
``materialize={"left": {"max_side": 64}, "right": {"max_side": 32}}``.

Lookup
------

1. ``path`` holds a store whose ``materialize.json`` matches the source and options: it is opened. A different
   source or options raise ``ValueError`` unless ``overwrite=True``. (``path=None`` picks a directory next to the
   canonical cache; with ``split=None`` ``path`` holds one directory per split.)
2. The canonical cache is on disk: the copy is converted from it, with no download.
3. Otherwise the download, the conversion and the write are one streaming pass (the canonical dataset is not
   written, and no intermediate files are kept). ``workers=`` sets the converter threads (default: up to 8).

A store is written to ``<path>.tmp`` and renamed when complete, so an interrupted run leaves nothing half written.

Chaining and provenance
-----------------------

A materialized dataset can be materialized again; ``materialize.json`` records the source, the options and the earlier
options. A ``MaterializeWarning`` says when a step would ask for more pixels than the copy has (nothing is
upscaled) or encode a JPEG a second time. Materialize from the canonical dataset to compress once.

``ResizedImageStorage``
-----------------------

Image columns are stored as restart-coded JPEG: a restart marker after every MCU, so any MCU decodes alone. The
store is an ordinary row store (``ds[i]`` works), and ``ds.loader(...)`` reads it through the planner, so the ``FAST``
site-1 decode (partial-MCU, CPU or CUDA) and the fused site-2 views apply:

.. code-block:: python

    loader = fast.loader(256, transforms=Compose(RandomResizedCrop(112), Flip(), Normalize()),
                         shuffle=True, workers=4, device="cuda")

The first ``loader`` call packs each image column once into ``_pack.<column>.<id>.bin`` next to the store (the same
bytes in one file, which the planner addresses by offset, with a per-node memory-mapped index), so the store takes
about twice the image bytes on disk.
