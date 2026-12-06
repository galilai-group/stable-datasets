import pickle
import tarfile
from pathlib import Path

import numpy as np

from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, DownloadInfo, Features, Image, Version
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, download

from ._cifar import CIFAR10_LABELS, CIFAR_N_CITATION, CLEAN_LABEL_FIELD, load_noisy_annotations, verify_clean_labels


_ANNOTATION_FIELDS = (
    "aggre_label",
    "worse_label",
    "random_label1",
    "random_label2",
    "random_label3",
)


class CIFAR10N(BaseDatasetBuilder):
    """CIFAR-10 training images with human-annotated CIFAR-10N labels."""

    VERSION = Version("1.0.1")

    SOURCE = DatasetSource(
        homepage="https://github.com/UCSC-REAL/cifar-10-100n",
        assets={
            "cifar": DownloadInfo(url="https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"),
            "annotations": DownloadInfo(
                url="https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt",
                filename="CIFAR-10_human.pt",
            ),
        },
        citation=CIFAR_N_CITATION,
        license="CC BY-NC 4.0",
    )

    def _info(self):
        return DatasetInfo(
            description=(
                "CIFAR-10N provides real-world, noisy human annotations for the CIFAR-10 training data (and no annotations on test data). "
                "Each image has multiple human annotation labels in addition to its ground-truth label present in CIFAR-10. "
                "Same as CIFAR-10, CIFAR-10N contains 50,000 32x32 color training images and 10,000 test images, "
                "categorized into 10 classes."
            ),
            features=Features(
                {
                    "image": Image(),
                    "label": ClassLabel(names=CIFAR10_LABELS),
                    **{name: ClassLabel(names=CIFAR10_LABELS) for name in _ANNOTATION_FIELDS},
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
                dest_folder=download_dir / "cifar10n",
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
            train = split == Split.TRAIN
            if train:
                images, labels = [], []
                for batch_idx in range(1, 6):
                    member = tar.extractfile(f"cifar-10-batches-py/data_batch_{batch_idx}")
                    if member is None:
                        raise ValueError(f"CIFAR-10 archive is missing data_batch_{batch_idx}.")
                    data_dict = pickle.loads(member.read(), encoding="latin1")
                    images.append(data_dict["data"].reshape((-1, 3, 32, 32)))
                    labels.extend(data_dict["labels"])

                images = np.concatenate(images, axis=0)
                images = np.transpose(images, (0, 2, 3, 1))
                clean_labels = np.asarray(labels, dtype=np.int64)
                annotations = load_noisy_annotations(
                    annotations_path,
                    (CLEAN_LABEL_FIELD, *_ANNOTATION_FIELDS),
                    len(images),
                    num_classes=10,
                )
                verify_clean_labels(annotations, clean_labels)
            else:
                member = tar.extractfile("cifar-10-batches-py/test_batch")
                if member is None:
                    raise ValueError("CIFAR-10 archive is missing test_batch.")
                data_dict = pickle.loads(member.read(), encoding="latin1")
                images = data_dict["data"].reshape((-1, 3, 32, 32))
                images = np.transpose(images, (0, 2, 3, 1))
                clean_labels = np.asarray(data_dict["labels"], dtype=np.int64)
                annotations = None

        for idx, (image, label) in enumerate(zip(images, clean_labels)):
            row = {
                "image": image,
                "label": int(label),
                **{
                    name: int(annotations[name][idx]) if annotations is not None else None
                    for name in _ANNOTATION_FIELDS
                },
            }
            yield idx, row
