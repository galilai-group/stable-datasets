import pickle
import tarfile

from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, DownloadInfo, Features, Image, Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._cifar import CIFAR100_LABELS, CIFAR100_SUPERCLASSES


class CIFAR100(BaseDatasetBuilder):
    """CIFAR-100 dataset, a variant of CIFAR-10 with 100 classes."""

    VERSION = Version("1.0.0")

    # Single source-of-truth for dataset provenance + download locations.
    SOURCE = DatasetSource(
        homepage="https://www.cs.toronto.edu/~kriz/cifar.html",
        assets={
            "train": DownloadInfo(url="https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"),
            "test": DownloadInfo(url="https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"),
        },
        citation="""@article{krizhevsky2009learning,
                         title={Learning multiple layers of features from tiny images},
                         author={Krizhevsky, Alex and Hinton, Geoffrey and others},
                         year={2009},
                         publisher={Toronto, ON, Canada}}""",
    )

    def _info(self):
        return DatasetInfo(
            description="""The CIFAR-100 dataset contains 50,000 32x32 color training images and 10,000 test images,
                           categorized into 100 classes, grouped into 20 superclasses. Each image has a 'fine' label
                           (the class it belongs to) and a 'coarse' label (the superclass it belongs to).""",
            features=Features(
                {
                    "image": Image(),
                    "label": ClassLabel(names=CIFAR100_LABELS),
                    "superclass": ClassLabel(names=CIFAR100_SUPERCLASSES),
                }
            ),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _iter_examples(self, data_path, split):
        """Generate examples from the tar.gz archive."""
        with tarfile.open(data_path, "r:gz") as tar:
            train = split == "train"
            split_file = "cifar-100-python/train" if train else "cifar-100-python/test"
            file = tar.extractfile(split_file).read()
            data = pickle.loads(file, encoding="latin1")
            images = data["data"].reshape((-1, 3, 32, 32)).transpose((0, 2, 3, 1))
            fine_labels = data["fine_labels"]
            coarse_labels = data["coarse_labels"]

            for idx, (image, fine_label, coarse_label) in enumerate(zip(images, fine_labels, coarse_labels)):
                yield (
                    idx,
                    {
                        "image": image,
                        "label": fine_label,
                        "superclass": coarse_label,
                    },
                )
