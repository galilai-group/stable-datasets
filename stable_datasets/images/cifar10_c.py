from stable_datasets.core.schema import DatasetInfo, DatasetSource, DownloadInfo, Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._cifar import CIFAR10_LABELS
from ._cifar_c import CIFAR_C_CITATION, cifar_c_features, iter_cifar_c_examples


class CIFAR10C(BaseDatasetBuilder):
    """CIFAR-10-C dataset with corrupted CIFAR-10 images."""

    VERSION = Version("1.0.0")

    SOURCE = DatasetSource(
        homepage="https://zenodo.org/records/2535967",
        assets={
            "test": DownloadInfo(url="https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"),
        },
        citation=CIFAR_C_CITATION,
    )

    def _info(self):
        return DatasetInfo(
            description="""CIFAR-10-C is a corrupted version of the CIFAR-10 dataset, with 19 different types of
                           corruptions applied to the images. The dataset consists of 10 classes and 5 levels
                           of severity per corruption type.""",
            features=cifar_c_features(CIFAR10_LABELS),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            license="CC BY 4.0",
            citation=self.SOURCE["citation"],
        )

    def _iter_examples(self, data_path, split, corruptions=None):
        """The split is unused: CIFAR-10-C only has a test split."""
        return iter_cifar_c_examples(data_path, "CIFAR-10-C", corruptions)
