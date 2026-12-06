import pickle
import tarfile
from pathlib import Path

from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, DownloadInfo, Features, Image, Version
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, download

from ._cifar import (
    CIFAR100_LABELS,
    CIFAR100_SUPERCLASSES,
    CIFAR_N_CITATION,
    CLEAN_LABEL_FIELD,
    load_noisy_annotations,
    verify_clean_labels,
)


_ANNOTATION_FIELDS = ("noisy_label",)


class CIFAR100N(BaseDatasetBuilder):
    """CIFAR-100 training images with human-annotated CIFAR-100N labels."""

    VERSION = Version("1.0.1")

    SOURCE = DatasetSource(
        homepage="https://github.com/UCSC-REAL/cifar-10-100n",
        assets={
            "cifar": DownloadInfo(url="https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"),
            "annotations": DownloadInfo(
                url="https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-100_human.pt",
                filename="CIFAR-100_human.pt",
            ),
        },
        citation=CIFAR_N_CITATION,
        license="CC BY-NC 4.0",
    )

    def _info(self):
        return DatasetInfo(
            description=(
                "CIFAR-100N provides real-world, noisy human annotations for the CIFAR-100 training data (and no annotations on test data)."
                "Each image has a noisy label based on the human annotations on top of its ground truth fine and coarse labels "
                "present in CIFAR-100. Same as CIFAR-100, CIFAR-100N dataset contains 50,000 32x32 color training images "
                "and 10,000 test images, categorized into 100 classes, grouped into 20 superclasses."
            ),
            features=Features(
                {
                    "image": Image(),
                    "label": ClassLabel(names=CIFAR100_LABELS),
                    "superclass": ClassLabel(names=CIFAR100_SUPERCLASSES),
                    "noisy_label": ClassLabel(names=CIFAR100_LABELS),
                }
            ),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            license=self.SOURCE["license"],
            citation=self.SOURCE["citation"],
        )

    def _candidate_splits(self):
        return [Split.TRAIN, Split.TEST]

    def _split_generators(self):
        assets = self._source()["assets"]
        download_dir = Path(self._raw_download_dir)
        paths = {
            "cifar": download(
                self._normalize_download_info(assets["cifar"], asset_name="cifar"),
                dest_folder=download_dir,
            ),
            "annotations": download(
                self._normalize_download_info(assets["annotations"], asset_name="annotations"),
                dest_folder=download_dir / "cifar100n",
            ),
        }
        return [
            SplitGenerator(
                name=Split.TRAIN,
                gen_kwargs={
                    "cifar_path": paths["cifar"],
                    "annotations_path": paths["annotations"],
                    "split": Split.TRAIN,
                },
            ),
            SplitGenerator(
                name=Split.TEST,
                gen_kwargs={
                    "cifar_path": paths["cifar"],
                    "split": Split.TEST,
                },
            ),
        ]

    def _iter_examples(self, cifar_path, split, annotations_path=None):
        with tarfile.open(cifar_path, "r:gz") as tar:
            train = split == "train"
            split_file = "cifar-100-python/train" if train else "cifar-100-python/test"
            file = tar.extractfile(split_file).read()
            data = pickle.loads(file, encoding="latin1")
            images = data["data"].reshape((-1, 3, 32, 32)).transpose((0, 2, 3, 1))
            clean_labels = data["fine_labels"]
            coarse_labels = data["coarse_labels"]

            if train:
                annotations = load_noisy_annotations(
                    annotations_path,
                    (CLEAN_LABEL_FIELD, *_ANNOTATION_FIELDS),
                    len(images),
                    num_classes=100,
                )
                verify_clean_labels(annotations, clean_labels)
            else:
                annotations = None

            for idx, (image, label) in enumerate(zip(images, clean_labels)):
                yield (
                    idx,
                    {
                        "image": image,
                        "label": int(label),
                        "superclass": int(coarse_labels[idx]),
                        **{
                            name: int(annotations[name][idx]) if annotations is not None else None
                            for name in _ANNOTATION_FIELDS
                        },
                    },
                )
