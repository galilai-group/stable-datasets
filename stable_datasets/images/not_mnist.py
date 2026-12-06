from stable_datasets.core.schema import ClassLabel, DatasetInfo, DatasetSource, DownloadInfo, Features, Image, Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._idx import IDX_SPLITS, idx_split_generators, iter_idx_examples


class NotMNIST(BaseDatasetBuilder):
    """NotMNIST Dataset that contains images of letters A-J."""

    VERSION = Version("1.0.0")

    # Single source-of-truth for dataset provenance + download locations.
    SOURCE = DatasetSource(
        homepage="https://yaroslavvb.blogspot.com/2011/09/notmnist-dataset.html",
        assets={
            "train_images": DownloadInfo(
                url="https://github.com/davidflanagan/notMNIST-to-MNIST/raw/refs/heads/master/train-images-idx3-ubyte.gz"
            ),
            "train_labels": DownloadInfo(
                url="https://github.com/davidflanagan/notMNIST-to-MNIST/raw/refs/heads/master/train-labels-idx1-ubyte.gz"
            ),
            "test_images": DownloadInfo(
                url="https://github.com/davidflanagan/notMNIST-to-MNIST/raw/refs/heads/master/t10k-images-idx3-ubyte.gz"
            ),
            "test_labels": DownloadInfo(
                url="https://github.com/davidflanagan/notMNIST-to-MNIST/raw/refs/heads/master/t10k-labels-idx1-ubyte.gz"
            ),
        },
        citation="""@misc{bulatov2011notmnist,
                          author={Yaroslav Bulatov},
                          title={notMNIST dataset},
                          year={2011},
                          url={http://yaroslavvb.blogspot.com/2011/09/notmnist-dataset.html}
                        }""",
    )

    def _info(self):
        return DatasetInfo(
            description="""A dataset that was created by Yaroslav Bulatov by taking some publicly available fonts and
            extracting glyphs from them to make a dataset similar to MNIST. There are 10 classes, with letters A-J.""",
            features=Features(
                {
                    "image": Image(),
                    "label": ClassLabel(names=list("ABCDEFGHIJ")),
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
