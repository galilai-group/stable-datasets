MNIST
=====

Overview
--------

The MNIST database is the classic handwritten-digit benchmark: 70,000 28×28 grayscale images of the digits 0 to 9, written by American Census Bureau employees and high-school students. The digits are size-normalized and centered in the frame.

- **Train**: 60,000 images
- **Test**: 10,000 images

.. image:: teasers/mnist_teaser.png
   :align: center
   :width: 90%

Data Structure
--------------

When accessing an example using ``ds[i]``, you will receive a dictionary with the following keys:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Key
     - Type
     - Description
   * - ``image``
     - ``PIL.Image.Image``
     - 28×28 grayscale image
   * - ``label``
     - int
     - Digit label (0-9)

Usage Example
-------------

**Basic Usage**

.. code-block:: python

    from stable_datasets.images import MNIST

    # First run will download + prepare cache, then return the split as a StableDataset
    ds = MNIST(split="train")

    # If you omit the split (split=None), you get a StableDatasetDict with all available splits
    ds_all = MNIST(split=None)

    sample = ds[0]
    print(sample.keys())  # {"image", "label"}

    # Optional: make it PyTorch-friendly
    ds_torch = ds.with_format("torch")

References
----------

- Official website: http://yann.lecun.com/exdb/mnist/
- License: not stated on the official website

Citation
--------

.. code-block:: bibtex

    @misc{lecun1998mnist,
      author={Yann LeCun and Corinna Cortes and Christopher J.C. Burges},
      title={The MNIST database of handwritten digits},
      year={1998},
      url={http://yann.lecun.com/exdb/mnist/}
    }
