from stable_datasets.core.schema import ClassLabel, Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._arff import arff_info, arff_source, iter_arff_examples


class MosquitoSound(BaseDatasetBuilder):
    """MosquitoSound timeseries classification dataset."""

    VERSION = Version("1.0.0")
    SOURCE = arff_source("MosquitoSound", citation="See dataset homepage.")

    def _info(self):
        return arff_info(
            self,
            "MosquitoSound audio-derived timeseries classification dataset.",
            ClassLabel(num_classes=2),
        )

    def _iter_examples(self, data_path, split):
        return iter_arff_examples(data_path, "MosquitoSound", split)
