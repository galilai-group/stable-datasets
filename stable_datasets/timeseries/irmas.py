"""IRMAS predominant musical instrument recognition dataset."""

import zipfile
from pathlib import PurePosixPath

from stable_datasets.core.schema import (
    Audio,
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Sequence,
    Value,
    Version,
)
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, bulk_download

from ._audio_utils import wav_bytes_to_audio


IRMAS_CLASSES = ["cel", "cla", "flu", "gac", "gel", "org", "pia", "sax", "tru", "vio", "voi"]
_CLASS_TO_IDX = {name: i for i, name in enumerate(IRMAS_CLASSES)}


class IRMAS(BaseDatasetBuilder):
    """IRMAS predominant musical instrument recognition dataset.

    Contains stereo musical audio excerpts annotated with predominant
    instrument(s) across 11 classes: cello (``cel``), clarinet (``cla``),
    flute (``flu``), acoustic guitar (``gac``), electric guitar (``gel``),
    organ (``org``), piano (``pia``), saxophone (``sax``), trumpet (``tru``),
    violin (``vio``), and human singing voice (``voi``).
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://zenodo.org/record/1290750",
        assets={
            "train": DownloadInfo(
                url="https://zenodo.org/record/1290750/files/IRMAS-TrainingData.zip?download=1",
                filename="IRMAS-TrainingData.zip",
            ),
            "test_part1": DownloadInfo(
                url="https://zenodo.org/record/1290750/files/IRMAS-TestingData-Part1.zip?download=1",
                filename="IRMAS-TestingData-Part1.zip",
            ),
            "test_part2": DownloadInfo(
                url="https://zenodo.org/record/1290750/files/IRMAS-TestingData-Part2.zip?download=1",
                filename="IRMAS-TestingData-Part2.zip",
            ),
            "test_part3": DownloadInfo(
                url="https://zenodo.org/record/1290750/files/IRMAS-TestingData-Part3.zip?download=1",
                filename="IRMAS-TestingData-Part3.zip",
            ),
        },
        citation="""@inproceedings{bosch2012comparison,
  title={A Comparison of Sound Segregation Techniques for Predominant Instrument Recognition in Musical Audio Signals},
  author={Bosch, Juan J. and Janer, Jordi and Fuhrmann, Ferdinand and Herrera, Perfecto},
  booktitle={Proceedings of the International Society for Music Information Retrieval Conference (ISMIR)},
  pages={559--564},
  year={2012}
}""",
    )

    def _info(self):
        return DatasetInfo(
            description="IRMAS: stereo musical excerpts annotated with 11 predominant instrument classes.",
            features=Features(
                {
                    "audio": Audio(),
                    "labels": Sequence(ClassLabel(names=IRMAS_CLASSES)),
                    "filename": Value("string"),
                }
            ),
            supervised_keys=("audio", "labels"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _split_generators(self):
        assets = self._source()["assets"]
        keys = ["train", "test_part1", "test_part2", "test_part3"]
        paths = dict(zip(keys, bulk_download([assets[k] for k in keys], dest_folder=self._raw_download_dir)))
        return [
            SplitGenerator(
                name=Split.TRAIN,
                gen_kwargs={"zip_paths": [paths["train"]], "split": "train"},
            ),
            SplitGenerator(
                name=Split.TEST,
                gen_kwargs={
                    "zip_paths": [paths["test_part1"], paths["test_part2"], paths["test_part3"]],
                    "split": "test",
                },
            ),
        ]

    def _iter_examples(self, zip_paths, split):
        idx = 0
        for zip_path in zip_paths:
            with zipfile.ZipFile(zip_path) as archive:
                for member in sorted(archive.namelist()):
                    if not member.lower().endswith(".wav"):
                        continue
                    path = PurePosixPath(member)
                    if split == "train":
                        labels = [_CLASS_TO_IDX[path.parent.name]]
                    else:
                        txt_member = member[:-4] + ".txt"
                        codes = [
                            line.strip()
                            for line in archive.read(txt_member).decode("utf-8").splitlines()
                            if line.strip()
                        ]
                        labels = [_CLASS_TO_IDX[code] for code in codes]
                    yield (
                        idx,
                        {
                            "audio": wav_bytes_to_audio(archive.read(member)),
                            "labels": labels,
                            "filename": path.name,
                        },
                    )
                    idx += 1
