from stable_datasets.core.schema import ClassLabel, Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._arff import arff_info, arff_source, iter_arff_examples


class CatsDogs(BaseDatasetBuilder):
    """CatsDogs timeseries classification dataset."""

    VERSION = Version("1.0.0")
    SOURCE = arff_source("CatsDogs", citation="N/A.")

    def _info(self):
        return arff_info(
            self,
            "CatsDogs audio-derived timeseries classification dataset.",
            ClassLabel(names=["cat", "dog"]),
        )

    def _iter_examples(self, data_path, split):
        return iter_arff_examples(data_path, "CatsDogs", split)
