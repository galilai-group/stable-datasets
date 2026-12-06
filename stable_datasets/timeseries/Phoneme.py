from stable_datasets.core.schema import ClassLabel, Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._arff import arff_info, arff_source, iter_arff_examples


class Phoneme(BaseDatasetBuilder):
    """Phoneme timeseries classification dataset."""

    VERSION = Version("1.0.0")
    SOURCE = arff_source("Phoneme", citation="See dataset homepage.")

    def _info(self):
        return arff_info(
            self,
            "Phoneme audio-derived timeseries classification dataset.",
            ClassLabel(num_classes=39),
        )

    def _iter_examples(self, data_path, split):
        return iter_arff_examples(data_path, "Phoneme", split)
