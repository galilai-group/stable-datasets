Linnaeus 5
==========

Overview
--------

The Linnaeus 5 dataset is a fine-grained image classification benchmark consisting of 8,000 RGB images across 5 classes: *berry*, *bird*, *dog*, *flower*, and *other*. Images are provided as 256×256 pixels. A unique feature of this dataset is the inclusion of a "negative" class (*other*) to test object recognition capabilities.

- **Train**: 6,000 images (1,200 per class)
- **Test**: 2,000 images (400 per class)

.. image:: teasers/linnaeus5_teaser.png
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
     - 256×256 RGB color image
   * - ``label``
     - int
     - Class label (0-4)

Usage Example
-------------

``Linnaeus5`` loads like every other dataset; see :doc:`Getting Started <index>`.

References
----------

- Official website: http://chaladze.com/l5/

Citation
--------

.. code-block:: bibtex

    @article{chaladze2017linnaeus,
      title={Linnaeus 5 dataset for machine learning},
      author={Chaladze, G and Kalatozishvili, L},
      journal={chaladze.com},
      year={2017}
    }