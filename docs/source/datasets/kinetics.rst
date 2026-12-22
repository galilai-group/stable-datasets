Kinetics
========

Overview
--------

**Kinetics** (400, 600, 700) is a large collection of human-action clips from YouTube. The videos are distributed by
third-party mirrors, so the builder reads a local tree and needs ``data_dir``:

.. code-block:: text

    data_dir/
      train/<class name>/<clip>.mp4
      val/<class name>/<clip>.mp4
      test/<class name>/<clip>.mp4      # optional

Class ids are the sorted class-folder names across all present splits.

.. image:: teasers/kinetics_teaser.png
   :align: center
   :width: 90%

*The figure is a schematic drawn from a synthetic clip, not Kinetics data: a clip window starts decoding at the
preceding keyframe and keeps only the frames it asks for.*

Usage
-----

.. code-block:: python

    from stable_datasets.core.schema import VideoStorage
    from stable_datasets.video import Kinetics

    ds = Kinetics(
        split="train",
        data_dir="/data/kinetics400",
        storage=VideoStorage(codec="h264", profile="baseline", fps=7.5, short_edge_px=384),
    )
    loader = ds.decode_loader(64, frames=16, shuffle=True)

Fields: ``video``, ``label`` (int32), ``class_name``, ``video_id``. See :doc:`/introduction/video_storage`.

Citation
--------

.. code-block:: bibtex

    @article{kay2017kinetics,
      title={The Kinetics Human Action Video Dataset},
      author={Kay, Will and Carreira, Joao and others},
      journal={arXiv preprint arXiv:1705.06950},
      year={2017}
    }
