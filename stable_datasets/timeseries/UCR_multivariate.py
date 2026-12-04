"""UEA/UCR multivariate time-series classification archive."""

import io
import zipfile
from pathlib import PurePosixPath

import numpy as np
from scipy.io import arff

from stable_datasets.core.schema import DatasetInfo, DatasetSource, DownloadInfo, Features, Series, Value, Version
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, download


def _decode_label(raw) -> str:
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


def _arff_rows(data_bytes: bytes):
    text = io.StringIO(data_bytes.decode("utf-8", errors="replace"))
    records, meta = arff.loadarff(text)
    field_names = list(meta.names())
    for row in records:
        label = _decode_label(row[field_names[-1]])
        if len(field_names) == 2 and hasattr(row[field_names[0]], "dtype") and row[field_names[0]].dtype.names:
            rel = row[field_names[0]]
            channels = [np.asarray(rel[col], dtype=np.float32) for col in rel.dtype.names]
            series = np.stack(channels, axis=1)
        else:
            vals = np.asarray([row[name] for name in field_names[:-1]], dtype=np.float32)
            series = vals[:, None] if vals.ndim == 1 else vals
        yield series, label


class UCRMultivariate(BaseDatasetBuilder):
    """UEA/UCR 2018 multivariate time-series classification archive."""

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="http://www.timeseriesclassification.com/dataset.php",
        assets={
            "archive": DownloadInfo(
                url="http://www.timeseriesclassification.com/Downloads/Archives/Multivariate2018_arff.zip",
                filename="Multivariate2018_arff.zip",
            ),
        },
        citation="""@article{bagnall2018uea,
  title={The UEA multivariate time series classification archive, 2018},
  author={Bagnall, Anthony and Dau, Hoang Anh and Lines, Jason and Flynn, Michael and Large, James and Bostrom, Aaron and Southam, Paul and Keogh, Eamonn},
  journal={arXiv preprint arXiv:1811.00075},
  year={2018}
}""",
    )

    def _info(self):
        return DatasetInfo(
            description="UEA/UCR 2018 multivariate time-series classification archive.",
            features=Features(
                {
                    "series": Series(dtype="float32"),
                    "label": Value("string"),
                    "dataset": Value("string"),
                }
            ),
            supervised_keys=("series", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _split_generators(self):
        archive_path = download(
            self._source()["assets"]["archive"],
            dest_folder=self._raw_download_dir,
        )
        return [
            SplitGenerator(name=Split.TRAIN, gen_kwargs={"data_path": archive_path, "split": "TRAIN"}),
            SplitGenerator(name=Split.TEST, gen_kwargs={"data_path": archive_path, "split": "TEST"}),
        ]

    def _iter_examples(self, data_path, split):
        suffix = f"_{split}.arff"
        idx = 0
        with zipfile.ZipFile(data_path) as archive:
            for member in sorted(archive.namelist()):
                path = PurePosixPath(member)
                if not path.name.endswith(suffix) or "__MACOSX" in path.parts:
                    continue
                dataset_name = path.parent.name
                try:
                    for series, label in _arff_rows(archive.read(member)):
                        yield (idx, {"series": series, "label": label, "dataset": dataset_name})
                        idx += 1
                except Exception:
                    continue
