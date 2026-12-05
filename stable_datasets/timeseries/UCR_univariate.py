"""UCR 2018 univariate time-series classification archive."""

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


class UCRUnivariate(BaseDatasetBuilder):
    """UCR 2018 univariate time-series classification archive."""

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="http://www.timeseriesclassification.com/dataset.php",
        assets={
            "archive": DownloadInfo(
                url="http://www.timeseriesclassification.com/Downloads/Archives/Univariate2018_arff.zip",
                filename="Univariate2018_arff.zip",
            ),
        },
        citation="""@article{dau2019ucr,
  title={The UCR time series archive},
  author={Dau, Hoang Anh and Bagnall, Anthony and Kamgar, Kaveh and Yeh, Chin-Chia Michael and Zhu, Yan and Gharghabi, Shaghayegh and Ratanamahatana, Chotirat Ann and Keogh, Eamonn},
  journal={IEEE/CAA Journal of Automatica Sinica},
  volume={6},
  number={6},
  pages={1293--1305},
  year={2019}
}""",
    )

    def _info(self):
        return DatasetInfo(
            description="UCR 2018 univariate time-series classification archive.",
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
        arff_suffix = f"_{split}.arff"
        txt_suffix = f"_{split}.txt"
        idx = 0
        with zipfile.ZipFile(data_path) as archive:
            names = sorted(archive.namelist())
            arff_datasets = set()
            for member in names:
                path = PurePosixPath(member)
                if "__MACOSX" in path.parts or not path.name.endswith(arff_suffix):
                    continue
                dataset_name = path.parent.name
                try:
                    text = io.StringIO(archive.read(member).decode("utf-8", errors="replace"))
                    records, meta = arff.loadarff(text)
                    fields = list(meta.names())
                    arff_datasets.add(dataset_name)
                    for row in records:
                        vals = np.asarray([row[f] for f in fields[:-1]], dtype=np.float32)[:, None]
                        label = _decode_label(row[fields[-1]])
                        yield (idx, {"series": vals, "label": label, "dataset": dataset_name})
                        idx += 1
                except Exception:
                    continue

            for member in names:
                path = PurePosixPath(member)
                if "__MACOSX" in path.parts or not path.name.endswith(txt_suffix):
                    continue
                dataset_name = path.parent.name
                if dataset_name in arff_datasets:
                    continue
                try:
                    arr = np.genfromtxt(io.BytesIO(archive.read(member)))
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    for row in arr:
                        yield (
                            idx,
                            {
                                "series": np.asarray(row[1:], dtype=np.float32)[:, None],
                                "label": str(int(row[0])),
                                "dataset": dataset_name,
                            },
                        )
                        idx += 1
                except Exception:
                    continue
