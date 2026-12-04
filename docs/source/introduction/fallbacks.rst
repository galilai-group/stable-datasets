Fallback warnings and zero-compile installs
===========================================

``stable-datasets`` has fast paths that need something extra: a C helper (``gcc`` and ``libjpeg-turbo8-dev``), an
optional package (``numba``, ``simplejpeg``, ``av``, ``nvcomp``, ``triton``) or a GPU. When one is missing, the library
**keeps working on a slower path** and tells you so once, with the fix, instead of falling back silently.

.. code-block:: text

    PerformanceWarning: stable_datasets: batched reads run on a Python os.pread thread pool (the GIL is held between
    reads) because the C helper could not be built (building pread_many failed: no C compiler (cc) on PATH); for the
    fast path install a C compiler (apt install build-essential; conda install -c conda-forge compilers), then run again

``PerformanceWarning`` (``stable_datasets.PerformanceWarning``, a ``UserWarning``) fires **once per reason per
process**, whatever the number of loaders, sources or batches. DataLoader workers are separate processes, so each warns
once for itself. Silence it like any warning:

.. code-block:: python

    import warnings
    from stable_datasets import PerformanceWarning

    warnings.simplefilter("ignore", PerformanceWarning)

Every fallback is still *recorded* when the warning is filtered, and ``explain()`` lists them.

See every degraded path in one place
------------------------------------

``loader.explain()`` ends with the fallbacks taken so far in this process; ``explain(analyze=True)`` reads a batch first,
so the paths the reads and decodes use are included:

.. code-block:: python

    print(loader.explain(analyze=True))

.. code-block:: text

      fallbacks (2): slower paths active in this process (PerformanceWarning)
        - [native:pread_many] batched reads run on a Python os.pread thread pool (the GIL is held between reads) because ...
        - [fast:jpeg_restart.gpu_canvas] FAST path 'jpeg_restart.gpu_canvas' is unavailable (Triton is not installed): ...

The same list is ``stable_datasets.core.fallbacks.active_fallbacks()`` (``{key: message}``); ``reset_fallbacks()`` forgets it
(tests). Library code reports a fallback with ``warn_once(key, message, fix=...)``.

What falls back, and what to install
------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Missing
     - Runs instead
     - Install for full speed
   * - ``pread_many`` C helper (no ``gcc``)
     - A thread pool of ``os.preadv`` calls: the GIL is released inside each read, concurrency stays bounded by
       ``threads``, the bytes are identical
     - ``apt install build-essential``
   * - ``jpeg_restart`` C helper (no ``gcc`` or libjpeg headers): re-coding
     - The ``numba`` port of the fast re-coder (identical bytes), ``jpegtran`` for frames it cannot take
     - ``pip install numba``, ``apt install libjpeg-turbo-progs``, or ``libjpeg-turbo8-dev`` plus a compiler
   * - the same helper: ``ImagePrep`` / ``jpeg_restart.encode``
     - Pillow's prebuilt libjpeg, one frame at a time, with ``restart_marker_blocks`` (identical bytes to the C
       encoder); ``simplejpeg`` plus re-coding on a Pillow that predates that option
     - a compiler and libjpeg headers
   * - ``ImagePrep`` baseline RGB frame that needs libjpeg to re-code (custom Huffman tables) and no ``jpegtran``
     - Pillow decodes and re-encodes it: valid restart JPEG, but **lossy** (warned separately). Progressive, CMYK,
       grayscale and EXIF-rotated frames never attempt a lossless re-code: ``ImagePrep`` decodes and encodes them on
       every path, with no extra warning
     - ``apt install libjpeg-turbo-progs``
   * - ``av`` (PyAV)
     - Pure-Python reference H.264 decoder
     - ``pip install av``
   * - Triton, or a CUDA device, for a registered GPU ``FAST`` path
     - The reference path (CPU workers), or plain PyTorch ops for views
     - ``pip install triton``; run on a GPU node
   * - the Triton H.264 decoder cannot take a batch
     - CPU decode of that batch
     - re-encode to one coded size and the supported subset
   * - ``obstore`` for ``http(s)://`` remote reads
     - One request per read on a ``requests`` thread pool: no coalescing across reads, no async fan-out, no
       prefetch overlap. ``s3://``, ``gs://`` and ``az://`` have no fallback and raise ``ImportError``
     - ``pip install 'stable-datasets[remote]'``
   * - ``shuffle=True`` over a remote dataset bigger than the ``CachedSource`` ``cache_limit`` (or a shared-file-system
       dataset bigger than each node's memory, read by several nodes)
     - A strictly uniform epoch order: every node touches every block each epoch, so the cache evicts what the next
       epoch needs and the dataset is re-read. One warning per process (key ``shuffle:uniform-exceeds-cache``)
     - ``shuffle="windowed"`` (or ``"auto"``) for the locality-aware order, or ``shuffle="uniform"`` to keep this order
       and silence the warning: see :doc:`cache`
   * - ``nvcomp`` for ``VolumeChunks(gpu=True)``
     - CPU zstd / lz4 decompression
     - ``pip install nvidia-nvcomp-cu12``
   * - ``torch.compile`` / ``jax.jit`` of a trailing op fails
     - The eager callable (``CompileFallbackWarning``, a ``PerformanceWarning``)
     - fix the op, or pass ``compile_custom_ops=False``

A missing package that has no equivalent (``zstandard`` for zstd chunks, ``torchcodec`` for MP4 stores) still raises an
``ImportError`` naming what to install.

Clean cluster nodes
-------------------

A wheel ships the C helpers prebuilt. From a source checkout, or with another libjpeg, the helpers are compiled on first
use; a SLURM node without ``gcc`` or ``libjpeg-turbo8-dev`` skips that and uses the table above. Nothing needs to be
installed to *run*, only to run *fast*: ``pip install numba simplejpeg av`` (prebuilt wheels, no compiler) covers the JPEG
and H.264 paths. Compile once on a build node and the cache (``~/.cache/stable-datasets``, or ``SDS_NATIVE_CACHE``) is
reused by every node that shares it.
