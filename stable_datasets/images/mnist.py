from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, DownloadInfo, Features, Image, Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._idx import IDX_SPLITS, idx_split_generators, iter_idx_examples


class MNIST(BaseDatasetBuilder):
    """MNIST Dataset using raw IDX files for digit classification."""

    VERSION = Version("1.0.0")

    SOURCE = DatasetSource(
        homepage="http://yann.lecun.com/exdb/mnist/",
        citation="""@misc{lecun1998mnist,
                          author={Yann LeCun and Corinna Cortes and Christopher J.C. Burges},
                          title={The MNIST database of handwritten digits},
                          year={1998},
                          url={http://yann.lecun.com/exdb/mnist/}
                        }""",
        assets={
            "train_images": DownloadInfo(
                url="https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz"
            ),
            "train_labels": DownloadInfo(
                url="https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz"
            ),
            "test_images": DownloadInfo(
                url="https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz"
            ),
            "test_labels": DownloadInfo(
                url="https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz"
            ),
        },
    )

    def _info(self):
        return DatasetInfo(
            description="""The MNIST database of handwritten digits, with a training set of 60,000 examples, and a test
            set of 10,000 examples.""",
            features=Features(
                {
                    "image": Image(),
                    "label": ClassLabel(num_classes=10),
                }
            ),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _candidate_splits(self):
        return IDX_SPLITS

    def _split_generators(self):
        return idx_split_generators(self)

    def _iter_examples(self, images_path, labels_path, split):
        return iter_idx_examples(images_path, labels_path)
