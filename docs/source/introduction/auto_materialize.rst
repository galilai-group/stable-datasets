Lazy datasets and ``loader.materialize``
========================================

Two things make the fastest layout one call away without learning storage classes: a dataset is *lazy* (creating it
costs nothing), and a loader can *materialize* the layout its own pipeline wants, once, when asked.

Lazy datasets
-------------

.. code-block:: python

    from stable_datasets.images import CIFAR10

    ds = CIFAR10(split="train")   # instant: nothing is downloaded or built
    ds.features, ds.info          # known without data
    ds[0], len(ds), iter(ds.loader(256))   # the first access downloads and builds the canonical store, once
    ds = CIFAR10(split="train").download()  # the same, spelled out; returns the dataset

If the split's store is already on disk, creating the dataset binds to it and still downloads nothing. The first build
writes the universal lossless store: for a dataset whose images are baseline JPEG, that is restart-coded JPEG
(``ResizedImageStorage()``: the same pixels, a restart marker after every MCU, so crops decode partially); every other
dataset keeps the row layout. An invalid ``split`` raises at the first access.

``ds.with_format(...)``, ``ds.with_transform(...)`` and ``ds.set_decode(...)`` stay lazy. ``ds.loader(...)`` of a
dataset that is not built returns a loader that waits: it builds the store when first used (iterated, ``len``,
``explain()``, ...), unless you call ``.materialize(...)`` on it first (below).

``loader.materialize(mode)``
----------------------------

.. code-block:: python

    loader = ds.loader(256, transforms=Compose(RandomResizedCrop(224), Flip()), workers=8)

    loader = loader.materialize("separate")    # another dataset next to ds; ds is untouched
    loader = loader.materialize("in_place")    # ds's own store is replaced; ds now reads the new one

    loader = ds.loader(256, transforms=..., materialize="separate")    # the same, as one call

Nothing is written unless you ask: ``materialize`` defaults to ``False``. There is no default ``mode`` and no boolean:
``True`` and ``"auto"`` raise a ``ValueError`` that names the two modes, because *replacing the store of a shared
dataset* and *writing a copy* are different decisions.

========================  =====================================================================================
``"separate"``            ``ds.materialize(storage, into=...)``: a new store (default: next to the canonical one,
                          named by the source id and options). A repeat call finds it through
                          ``materialize.json`` and writes nothing; ``ds`` is not touched.
``"in_place"``            The store ``ds`` reads is replaced and ``ds`` rebinds to it. When the JPEGs only need
                          restart markers it is the lossless ``ds.reencode()`` (one Lance fragment at a time, no
                          second copy). When the layout changes (resize, re-chunk, new codec) the new store is
                          built in ``<store>.inplace``, swapped in by a rename, and the old one is deleted: a log
                          message says so. Every later load of that split opens the new store.
========================  =====================================================================================

``loader.materialize(mode, *, into=None, storage=None, **overrides)``

``mode``
    ``"separate"`` or ``"in_place"``; required.
``into``
    Where the separate dataset goes. ``ValueError`` with ``"in_place"``.
``**overrides``
    Fields of the inferred layout to change, and only those: ``loader.materialize("separate", short_edge=256)``.
``storage``
    A whole layout that replaces the inferred one (``storage=VolumeStorage(chunk=32)``). Not together with overrides.

It returns a new loader over the same ``ds.loader(...)`` arguments (the old one is closed), or the *same* loader, at
once and writing nothing, when the dataset already has the layout. Call it before iterating.

``ds.loader(..., materialize=...)`` takes ``False`` (the default), ``"separate"`` or ``"in_place"`` and nothing else;
it has no ``into``, ``storage`` or overrides, so use the method for those.

One pass from the download
~~~~~~~~~~~~~~~~~~~~~~~~~~

If the dataset is not on disk, ``materialize`` downloads and converts straight into the target layout: the canonical
store is never written, so there is no raw copy to delete. ``"separate"`` leaves ``ds`` unbuilt (its first access
still builds the canonical store); ``"in_place"`` writes the converted store *as* ``ds``'s canonical store, so the next
``CIFAR10(split="train")`` opens it.

What layout does the pipeline want?
-----------------------------------

``infer_storage(loader, **overrides)`` is the small primitive underneath. It reads the loader's transform chain and the
dataset's features and returns a ``Storage`` (or ``None`` when nothing would help):

========  ===========================================================  ======================================
Modality  Inferred layout                                              No-op when
========  ===========================================================  ======================================
Image     ``ResizedImageStorage()``: restart-coded JPEG, lossless;     the images already are restart-coded
          resolution is never reduced (ask with ``max_side=``)         JPEG
Video     ``VideoStorage(codec, short_edge)``: ``"jpeg"`` when a       the store's codec can serve the
          ``PatchMask`` or a clip ``stride > 1`` needs frames          pipeline and its short edge is not
          decoded alone, else ``"h264"``; ``short_edge`` from a        below the one needed
          leading ``Resize``
Volume    ``VolumeStorage(chunk)``: per axis the largest power of      every volume already has that chunk
          two not above half the crop (at least 8), from a 3D crop
          or ``Foreground(size=...)``
Other     none: audio, series and text have no faster layout
========  ===========================================================  ======================================

.. code-block:: python

    from stable_datasets import infer_storage

    infer_storage(loader)                    # ResizedImageStorage(restart_interval=1)
    infer_storage(loader, short_edge=256)    # the same layout with the fields you named changed

Choices that the pipeline cannot tell are not guessed: the frame rate of a video (the source rate is unknown, so ``fps``
is an override), and a downscale. A pipeline that needs a layout the stored one cannot serve (a ``PatchMask`` over an
H.264 store) raises with the ``storage=`` to pass. A conversion that is lossy (images that are not baseline JPEG are
decoded and re-encoded) raises a ``MaterializeWarning`` first.

``explain()`` prints a one-line hint when materializing would help::

    tip: call loader.materialize("separate") or loader.materialize("in_place") to store images as restart-coded JPEG (ResizedImageStorage(...))

Several processes
-----------------

With several ranks, rank 0 writes once and the others wait (``torch.distributed.barrier()`` when a process group is
initialized, else the store's file lock) and then open what it wrote, so no rank repeats the conversion. The rank and
world size come from the process group, the launcher's ``RANK`` / ``WORLD_SIZE`` or the loader's ``rank`` / ``world_size``
arguments. An ``"in_place"`` call on a rank whose dataset still holds the replaced store reopens the new one.
