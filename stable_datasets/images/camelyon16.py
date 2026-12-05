"""CAMELYON16: whole-slide images of lymph node sections, stored as tiles."""

import csv
import os
from pathlib import Path

from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, Features, Mask, Version
from stable_datasets.core.schema import Image as ImageFeature
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, _default_dest_folder
from stable_datasets.storage import TileStorage


_HOMEPAGE = "https://camelyon16.grand-challenge.org/Data/"
_DIRECTORY = "camelyon16"


class CAMELYON16(BaseDatasetBuilder):
    """CAMELYON16 (Cancer Metastases in Lymph Nodes 2016).

    Abstract
    399 whole-slide images (WSI) of H&E-stained sentinel lymph node sections of breast cancer patients, from two
    Dutch centers (Radboud University Medical Center and University Medical Center Utrecht), with pixel-level
    annotations of the metastases. Released for the ISBI 2016 challenge on detecting lymph node metastases.

    Content

    - Slides: pyramidal TIFFs, 0.226-0.243 microns per pixel at level 0 (40x), often 100,000 x 200,000 pixels and
      most of it glass.
    - Splits: train (160 normal and 110 tumor slides) and test (129 slides, labelled by the challenge's
      ``reference.csv``).
    - Masks: the ground-truth metastasis mask of each tumor slide (``tumor_001_mask.tif``, one pyramid like the
      slide's); a slide without one gets an all-zero mask.
    - Labels: slide-level, 0 = normal, 1 = tumor.

    Storage
    The dataset is stored as tiles (:class:`~stable_datasets.storage.TileStorage`): 512 x 512 restart-coded JPEG
    tiles of pyramid levels 1-2 (about 0.45 and 0.9 microns per pixel) that hold at least 5% tissue, with the mask
    tiles on the same grid and each tile's tissue fraction. Pass ``storage=TileStorage(...)`` to choose other
    levels or tile sizes. ``ds.loader(...)`` then decodes only the part of a tile a crop covers, and
    ``sampler=Tissue(...)`` draws tiles of tissue instead of glass.

    Download
    The slides are large (about 700 GB) and cannot be fetched automatically. Download the data from the challenge
    page (https://camelyon16.grand-challenge.org/Data/; also on GigaDB and the AWS Open Data registry) and unpack it
    into ``<download_dir>/camelyon16/`` (``download_dir`` defaults to ``~/.stable-datasets/downloads``). Any layout
    works as long as the files keep their names: ``normal_NNN.tif`` and ``tumor_NNN.tif`` (train), ``test_NNN.tif``
    (test), ``<slide>_mask.tif`` (masks) and, for the test labels, ``reference.csv``. Reading the slides needs
    ``pip install tifffile imagecodecs`` (or ``openslide-python`` with the OpenSlide library).
    """

    VERSION = Version("1.0.0")

    SOURCE = DatasetSource(
        homepage=_HOMEPAGE,
        assets={},  # manual download, see the class docstring
        license="CC0 1.0",
        citation="""@article{bejnordi2017diagnostic,
            title={Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women
                   With Breast Cancer},
            author={Ehteshami Bejnordi, Babak and Veta, Mitko and van Diest, Paul Johannes and van Ginneken, Bram
                    and Karssemeijer, Nico and Litjens, Geert and others},
            journal={JAMA},
            volume={318},
            number={22},
            pages={2199--2210},
            year={2017},
            doi={10.1001/jama.2017.14585}
        }""",
    )

    STORAGE = TileStorage(tile=512, levels=(1, 2), min_tissue=0.05)

    def _info(self):
        return DatasetInfo(
            description=(
                "CAMELYON16: 399 H&E whole-slide images of lymph node sections with metastasis masks, stored as "
                "tiles of two pyramid levels with each tile's tissue fraction."
            ),
            features=Features(
                {
                    "image": ImageFeature(),
                    "mask": Mask(dtype="uint8"),
                    "label": ClassLabel(names=["normal", "tumor"]),
                }
            ),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            license=self.SOURCE["license"],
            citation=self.SOURCE["citation"],
        )

    def _candidate_splits(self) -> list:
        return [Split.TRAIN, Split.TEST]

    def _split_generators(self):
        root = _find_root(Path(getattr(self, "_raw_download_dir", None) or _default_dest_folder()))
        return [
            SplitGenerator(name=name, gen_kwargs={"root": root, "split": name}) for name in (Split.TRAIN, Split.TEST)
        ]

    def _iter_examples(self, root, split):
        """Yield ``(slide name, {image: slide path, mask: mask path or None, label})`` in name order."""
        masks = {p.name[: -len("_mask.tif")]: p for p in root.rglob("*_mask.tif")}
        slides = sorted(p for p in root.rglob("*.tif") if not p.name.endswith("_mask.tif"))
        if split == Split.TRAIN:
            labels = {
                p.stem: int(p.stem.startswith("tumor_")) for p in slides if p.stem.startswith(("normal_", "tumor_"))
            }
        else:
            labels = _test_labels(root)
        found = {p.stem: p for p in slides}
        missing = sorted(set(labels) - set(found))
        if missing or not labels:
            raise FileNotFoundError(
                f"CAMELYON16 {split}: {'no slides' if not labels else f'missing {missing[:3]}'} under {root}. "
                f"Download them from {_HOMEPAGE} (see the CAMELYON16 documentation)."
            )
        for name in sorted(labels):
            mask = masks.get(name)
            yield (
                name,
                {
                    "image": str(found[name]),
                    "mask": None if mask is None else str(mask),
                    "label": labels[name],
                },
            )


def _find_root(download_dir: Path) -> Path:
    root = download_dir / _DIRECTORY
    if not root.is_dir():
        raise FileNotFoundError(
            f"CAMELYON16 must be downloaded manually (about 700 GB). Download it from {_HOMEPAGE} and unpack it "
            f"into {root}{os.sep}"
        )
    return root


def _test_labels(root: Path) -> dict[str, int]:
    """``{slide: 0 | 1}`` from the challenge's ``reference.csv`` (rows ``test_001,Normal,...``)."""
    paths = sorted(root.rglob("reference.csv"))
    if not paths:
        raise FileNotFoundError(f"CAMELYON16 test: reference.csv is not under {root}; download it from {_HOMEPAGE}")
    with open(paths[0], newline="") as f:
        return {
            row[0].strip(): int(row[1].strip().lower() == "tumor")
            for row in csv.reader(f)
            if len(row) > 1 and row[0].strip().startswith("test_")
        }
