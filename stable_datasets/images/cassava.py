"""Cassava leaf disease image classification dataset."""

import zipfile
from pathlib import PurePosixPath

from stable_datasets.core.schema import (
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Image,
    Value,
    Version,
)
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, download


CASSAVA_CLASSES = ["cbb", "cmd", "cbsd", "cgm", "healthy"]
_CLASS_TO_IDX = {name: i for i, name in enumerate(CASSAVA_CLASSES)}


class Cassava(BaseDatasetBuilder):
    """Cassava leaf disease classification dataset.

    Contains photographs of cassava plants across 5 classes (4 diseases plus
    healthy) organized into train, validation, and test splits.
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://www.kaggle.com/c/cassava-disease",
        assets={
            "archive": DownloadInfo(
                url="https://storage.googleapis.com/emcassavadata/cassavaleafdata.zip",
                filename="cassavaleafdata.zip",
            ),
        },
        citation="""@article{mwebaze2019icassava,
  title={iCassava 2019 Fine-Grained Visual Categorization Challenge},
  author={Mwebaze, Ernest and Gebru, Timnit and Frome, Andrea and Nsumba, Solomon and Tusubira, Jeremy},
  journal={arXiv preprint arXiv:1908.02900},
  year={2019}
}""",
    )

    def _info(self):
        return DatasetInfo(
            description="Cassava leaf disease image classification across 5 plant health categories.",
            features=Features(
                {
                    "image": Image(),
                    "label": ClassLabel(names=CASSAVA_CLASSES),
                    "filename": Value("string"),
                }
            ),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _split_generators(self):
        archive_path = download(
            self._source()["assets"]["archive"],
            dest_folder=self._raw_download_dir,
        )
        return [
            SplitGenerator(name=Split.TRAIN, gen_kwargs={"data_path": archive_path, "split": "train"}),
            SplitGenerator(name=Split.VALIDATION, gen_kwargs={"data_path": archive_path, "split": "validation"}),
            SplitGenerator(name=Split.TEST, gen_kwargs={"data_path": archive_path, "split": "test"}),
        ]

    def _iter_examples(self, data_path, split):
        with zipfile.ZipFile(data_path) as archive:
            idx = 0
            for name in sorted(archive.namelist()):
                path = PurePosixPath(name)
                if path.suffix.lower() not in {".jpg", ".jpeg"} or len(path.parts) < 4:
                    continue
                if path.parts[1] != split:
                    continue
                folder = path.parts[2]
                label = _CLASS_TO_IDX.get(folder, -1)
                yield (
                    idx,
                    {
                        "image": archive.read(name),
                        "label": label,
                        "filename": path.name,
                    },
                )
                idx += 1
