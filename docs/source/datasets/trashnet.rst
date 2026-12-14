TrashNet
========

Overview
--------

TrashNet contains 2,527 RGB images of household waste in six classes.
Images in the resized archive are 512 x 384 pixels. The download comes from
the authors' Hugging Face dataset, linked from the original repository.
macOS metadata files are excluded.

The authors' `split files <https://github.com/garythung/trashnet/tree/6fa2b878c6c1b4304b91109070ce0edf9279bb31/data>`_
define ``train`` (1,768 images), ``validation`` (328), and ``test`` (431).
The files are named ``one-indexed-files-notrash_{train,val,test}.txt``.
Despite their names, they include all six classes, including trash.
The builder maps the one-based class IDs to the zero-based labels below.

.. figure:: teasers/trashnet_teaser.png
   :align: center
   :width: 90%
   :alt: Real TrashNet images, one example per class.

   One actual dataset image per class, generated with ``generate_teaser.py``.

.. list-table:: Class counts
   :header-rows: 1

   * - Label
     - Class
     - Total
     - Train
     - Validation
     - Test
   * - 0
     - cardboard
     - 403
     - 287
     - 46
     - 70
   * - 1
     - glass
     - 501
     - 354
     - 65
     - 82
   * - 2
     - metal
     - 410
     - 286
     - 56
     - 68
   * - 3
     - paper
     - 594
     - 403
     - 83
     - 108
   * - 4
     - plastic
     - 482
     - 347
     - 61
     - 74
   * - 5
     - trash
     - 137
     - 91
     - 17
     - 29

Data Structure
--------------

Each example is a dictionary containing:

- ``image``: a decoded RGB ``PIL.Image.Image``.
- ``label``: an integer from 0 to 5, in the class order above.

Usage Example
-------------

.. code-block:: python

    from stable_datasets.images import TrashNet

    dataset = TrashNet(split="train")
    sample = dataset[0]
    class_names = dataset.info.features["label"].names
    print(class_names[sample["label"]])

Reproduce the figure from the repository root:

.. code-block:: bash

    python generate_teaser.py --name TrashNet --num-samples 6 --output docs/source/datasets/teasers/trashnet_teaser.png

References
----------

- Homepage: https://github.com/garythung/trashnet
- License: MIT

Citation
--------

.. code-block:: bibtex

    @misc{thung2016trashnet,
        author = {Thung, Gary and Yang, Mindy},
        title = {{TrashNet}: Dataset of Images of Trash},
        year = {2016},
        howpublished = {GitHub repository},
        url = {https://github.com/garythung/trashnet}
    }
