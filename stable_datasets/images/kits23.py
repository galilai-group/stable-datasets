"""KiTS23: kidney, tumour and cyst CT volumes with segmentation masks."""

import os
from pathlib import Path

from stable_datasets.core.schema import DatasetInfo, DatasetSource, Features, Value, Version, Volume
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, _default_dest_folder


_REPO_URL = "https://github.com/neheller/kits23"


class KiTS23(BaseDatasetBuilder):
    """KiTS23 (2023 Kidney and Kidney Tumor Segmentation challenge).

    Abstract
    Contrast-enhanced abdominal CT volumes of patients who underwent nephrectomy for suspected renal cancer, each with a
    voxel-level segmentation of the kidneys, tumors and cysts.

    Context
    Collected at the University of Minnesota Medical Center and annotated by medical students and radiologists, KiTS23
    is the third edition of the KiTS challenge and the standard benchmark for 3D kidney tumor segmentation. Scan
    shapes and voxel spacings vary from case to case, which makes it the reference use of
    :class:`~stable_datasets.core.features.Volume` and :class:`~stable_datasets.storage.VolumeStorage`.

    Content

    - ``image``: the CT volume in Hounsfield units, ``int16``, axes ``(slices, height, width)`` as stored in
      ``imaging.nii.gz``.
    - ``mask``: the aligned ``uint8`` segmentation (``segmentation.nii.gz``): 0 background, 1 kidney, 2 tumor, 3 cyst.
    - ``case``: the case id, e.g. ``case_00000``.
    - Splits: ``train`` holds the 489 publicly annotated cases (the challenge test labels are withheld).

    Download
    The imaging data is fetched by the challenge's own script, so it is not downloaded automatically. Clone
    https://github.com/neheller/kits23, run ``pip install -e . && kits23_download_data`` (about 40 GB with the
    segmentations) and place the resulting ``dataset`` folder (``case_*/imaging.nii.gz`` and
    ``case_*/segmentation.nii.gz``) in the builder's download directory (``download_dir``, default
    ``~/.stable-datasets/downloads``) as ``kits23/dataset``. Reading NIfTI files needs ``pip install nibabel``;
    ``storage=VolumeStorage(chunk=64, spacing=1.5)`` stores resampled, chunked volumes.
    """

    VERSION = Version("1.0.0")

    SOURCE = DatasetSource(
        homepage="https://kits-challenge.org/2023/",
        assets={},  # manual download, see the class docstring
        license="CC BY-NC-SA 4.0",
        citation="""@article{heller2023kits21,
                    title={The KiTS21 Challenge: Automatic segmentation of kidneys, renal tumors, and renal cysts
                           in corticomedullary-phase CT},
                    author={Heller, Nicholas and others},
                    journal={arXiv preprint arXiv:2307.01984},
                    year={2023}}""",
    )

    def _info(self):
        return DatasetInfo(
            description="""KiTS23: 489 abdominal CT volumes with kidney, tumor and cyst segmentations, as
                aligned variable-shape 3D volumes.""",
            features=Features(
                {
                    "image": Volume("int16"),
                    "mask": Volume("uint8", kind="label"),
                    "case": Value("string"),
                }
            ),
            supervised_keys=("image", "mask"),
            homepage=self.SOURCE["homepage"],
            license=self.SOURCE["license"],
            citation=self.SOURCE["citation"],
        )

    def _candidate_splits(self) -> list:
        return [Split.TRAIN]

    def _split_generators(self):
        root = _find_dataset(Path(getattr(self, "_raw_download_dir", None) or _default_dest_folder()))
        return [SplitGenerator(name=Split.TRAIN, gen_kwargs={"root": root})]

    def _iter_examples(self, root):
        for case in sorted(root.glob("case_*")):
            image, mask = case / "imaging.nii.gz", case / "segmentation.nii.gz"
            if image.exists() and mask.exists():
                yield case.name, {"image": str(image), "mask": str(mask), "case": case.name}


def _find_dataset(download_dir: Path) -> Path:
    """The folder of ``case_*`` directories in ``download_dir`` (``kits23/dataset``, ``kits23`` or ``dataset``)."""
    for candidate in (download_dir / "kits23" / "dataset", download_dir / "kits23", download_dir / "dataset"):
        if any(candidate.glob("case_*/imaging.nii.gz")):
            return candidate
    raise FileNotFoundError(
        f"KiTS23 must be downloaded with the challenge's script ({_REPO_URL}: run `kits23_download_data`). Place "
        f"its 'dataset' folder (case_*/imaging.nii.gz, case_*/segmentation.nii.gz) in "
        f"{download_dir}{os.sep}kits23{os.sep}dataset"
    )
