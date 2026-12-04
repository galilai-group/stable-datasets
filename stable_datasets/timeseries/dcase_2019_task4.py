"""DCASE 2019 Task 4 synthetic sound-event detection dataset."""

import csv
import io
import zipfile
from collections import defaultdict

from stable_datasets.core.schema import (
    Audio,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Sequence,
    Value,
    Version,
)
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, download

from ._audio_utils import wav_bytes_to_audio


class DCASE2019Task4(BaseDatasetBuilder):
    """DCASE 2019 Task 4 synthetic polyphonic sound-event detection dataset.

    Contains 10-second Scaper-generated synthetic audio clips with strong
    sound-event annotations (event label, onset, and offset timestamps).
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://zenodo.org/record/2583796",
        assets={
            "train": DownloadInfo(
                url="https://zenodo.org/record/2583796/files/Synthetic_dataset.zip?download=1",
                filename="Synthetic_dataset.zip",
            ),
        },
        citation="""@inproceedings{turpault2019sound,
  title={Sound event detection in domestic environments with weakly labeled data and soundscape synthesis},
  author={Turpault, Nicolas and Serizel, Romain and Parag Shah, Ankit and Salamon, Justin},
  booktitle={Proceedings of the Detection and Classification of Acoustic Scenes and Events 2019 Workshop (DCASE2019)},
  year={2019}
}""",
    )

    def _info(self):
        return DatasetInfo(
            description="DCASE 2019 Task 4 synthetic 10-second clips for polyphonic sound-event detection.",
            features=Features(
                {
                    "audio": Audio(),
                    "event_labels": Sequence(Value("string")),
                    "onsets": Sequence(Value("float32")),
                    "offsets": Sequence(Value("float32")),
                    "filename": Value("string"),
                }
            ),
            supervised_keys=("audio", "event_labels"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _split_generators(self):
        data_path = download(
            self._source()["assets"]["train"],
            dest_folder=self._raw_download_dir,
        )
        return [SplitGenerator(name=Split.TRAIN, gen_kwargs={"data_path": data_path})]

    def _iter_examples(self, data_path):
        with zipfile.ZipFile(data_path) as archive:
            events_by_file: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
            with archive.open("synthetic_dataset.csv") as handle:
                reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"), delimiter="\t")
                for row in reader:
                    fname = row["filename"].strip()
                    label = row["event_label"].strip().replace("_", " ")
                    onset = float(row["onset"])
                    offset = float(row["offset"])
                    events_by_file[fname].append((label, onset, offset))

            for idx, fname in enumerate(sorted(events_by_file)):
                events = events_by_file[fname]
                audio = wav_bytes_to_audio(archive.read(f"audio/train/synthetic/{fname}"))
                yield (
                    idx,
                    {
                        "audio": audio,
                        "event_labels": [e[0] for e in events],
                        "onsets": [e[1] for e in events],
                        "offsets": [e[2] for e in events],
                        "filename": fname,
                    },
                )
