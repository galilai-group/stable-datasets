import tempfile
import zipfile
from pathlib import Path

import numpy as np

from stable_datasets.core.schema import (
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Sequence,
    Value,
    Version,
)
from stable_datasets.core.utils import BaseDatasetBuilder, load_from_tsfile_to_dataframe

from ._arff import label_name
from ._zip_utils import find_zip_member


class JapaneseVowels(BaseDatasetBuilder):
    """JapaneseVowels multivariate timeseries classification dataset."""

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="http://www.timeseriesclassification.com/description.php?Dataset=JapaneseVowels",
        assets={
            "train": DownloadInfo(url="http://www.timeseriesclassification.com/Downloads/JapaneseVowels.zip"),
            "test": DownloadInfo(url="http://www.timeseriesclassification.com/Downloads/JapaneseVowels.zip"),
        },
        citation="See dataset homepage.",
    )
    SEQUENCE_LENGTH = 29

    def _info(self):
        return DatasetInfo(
            description="JapaneseVowels multivariate timeseries classification dataset.",
            features=Features(
                {
                    "series": Sequence(Sequence(Value("float32"))),
                    "label": ClassLabel(names=[f"speaker_{idx}" for idx in range(9)]),
                }
            ),
            supervised_keys=("series", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _iter_examples(self, data_path, split):
        with zipfile.ZipFile(data_path) as archive:
            member = find_zip_member(archive, f"JapaneseVowels_{split.upper()}.ts")
            with tempfile.TemporaryDirectory() as tmp:
                archive.extract(member, tmp)
                ts_path = Path(tmp) / member
                x_df, labels = load_from_tsfile_to_dataframe(ts_path)

        dims = []
        for col in x_df.columns:
            dims.append(np.stack(list(x_df[col].map(lambda x: x.reindex(range(self.SEQUENCE_LENGTH))))))
        series = np.nan_to_num(np.stack(dims, axis=-1).astype("float32"))
        label_to_id = {name: idx for idx, name in enumerate(sorted({label_name(v) for v in labels}))}

        for idx, (x, y) in enumerate(zip(series, labels)):
            yield idx, {"series": x, "label": label_to_id[label_name(y)]}
