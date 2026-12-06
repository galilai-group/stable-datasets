from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, DownloadInfo, Features, Image, Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._idx import IDX_SPLITS, idx_split_generators, iter_idx_examples


_BASE_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"


class FashionMNIST(BaseDatasetBuilder):
    """Grayscale image classification.

    `Fashion-MNIST` is a dataset of Zalando's article images consisting of a training set of 60,000 examples
    and a test set of 10,000 examples. Each example is a 28x28 grayscale image, associated with a label from 10 classes.
    """

    VERSION = Version("1.0.0")

    # Single source-of-truth for dataset provenance + download locations.
    SOURCE = DatasetSource(
        homepage="https://github.com/zalandoresearch/fashion-mnist",
        assets={
            "train_images": DownloadInfo(url=_BASE_URL + "train-images-idx3-ubyte.gz"),
            "train_labels": DownloadInfo(url=_BASE_URL + "train-labels-idx1-ubyte.gz"),
            "test_images": DownloadInfo(url=_BASE_URL + "t10k-images-idx3-ubyte.gz"),
            "test_labels": DownloadInfo(url=_BASE_URL + "t10k-labels-idx1-ubyte.gz"),
        },
        citation="""@article{xiao2017fashion,
                         title={Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms},
                         author={Xiao, Han and Rasul, Kashif and Vollgraf, Roland},
                         journal={arXiv preprint arXiv:1708.07747},
                         year={2017}}""",
    )

    def _info(self):
        return DatasetInfo(
            description="Fashion-MNIST is a dataset of Zalando's article images for image classification tasks.",
            features=Features(
                {
                    "image": Image(),
                    "label": ClassLabel(
                        names=[
                            "T-shirt/top",
                            "Trouser",
                            "Pullover",
                            "Dress",
                            "Coat",
                            "Sandal",
                            "Shirt",
                            "Sneaker",
                            "Bag",
                            "Ankle boot",
                        ]
                    ),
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
