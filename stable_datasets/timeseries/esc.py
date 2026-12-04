"""ESC-50 / ESC-10 environmental sound classification dataset."""

import csv
import io
import zipfile
from pathlib import PurePosixPath

from stable_datasets.core.schema import (
    Audio,
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Value,
    Version,
)
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, download

from ._audio_utils import wav_bytes_to_audio


ESC50_COARSE_CLASSES = [
    "animals",
    "natural_soundscapes_and_water",
    "human_non_speech",
    "interior_domestic",
    "exterior_urban",
]

FINE_TO_COARSE = {
    "dog": 0,
    "rooster": 0,
    "pig": 0,
    "cow": 0,
    "frog": 0,
    "cat": 0,
    "hen": 0,
    "insects": 0,
    "sheep": 0,
    "crow": 0,
    "rain": 1,
    "sea_waves": 1,
    "crackling_fire": 1,
    "crickets": 1,
    "chirping_birds": 1,
    "water_drops": 1,
    "wind": 1,
    "pouring_water": 1,
    "toilet_flush": 1,
    "thunderstorm": 1,
    "crying_baby": 2,
    "sneezing": 2,
    "clapping": 2,
    "breathing": 2,
    "coughing": 2,
    "footsteps": 2,
    "laughing": 2,
    "brushing_teeth": 2,
    "snoring": 2,
    "drinking_sipping": 2,
    "door_wood_knock": 3,
    "mouse_click": 3,
    "keyboard_typing": 3,
    "door_wood_creaks": 3,
    "can_opening": 3,
    "washing_machine": 3,
    "vacuum_cleaner": 3,
    "clock_alarm": 3,
    "clock_tick": 3,
    "glass_breaking": 3,
    "helicopter": 4,
    "chainsaw": 4,
    "siren": 4,
    "car_horn": 4,
    "engine": 4,
    "train": 4,
    "church_bells": 4,
    "airplane": 4,
    "fireworks": 4,
    "hand_saw": 4,
}


class ESC50(BaseDatasetBuilder):
    """ESC-50 / ESC-10 environmental sound classification dataset.

    Contains 2,000 5-second environmental audio recordings across 50 classes
    (5 major categories) prearranged into 5 cross-validation folds, with an
    ``esc10`` flag identifying the 400-clip ESC-10 subset.
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://github.com/karolpiczak/ESC-50",
        assets={
            "train": DownloadInfo(
                url="https://github.com/karoldvl/ESC-50/archive/master.zip",
                filename="ESC-50-master.zip",
            ),
        },
        citation="""@inproceedings{piczak2015esc,
  title={ESC: Dataset for Environmental Sound Classification},
  author={Piczak, Karol J.},
  booktitle={Proceedings of the 23rd ACM International Conference on Multimedia},
  pages={1015--1018},
  year={2015}
}""",
        license="CC BY-NC 3.0",
    )

    def _info(self):
        return DatasetInfo(
            description="ESC-50: 2,000 5-second environmental audio recordings across 50 classes and 5 folds.",
            features=Features(
                {
                    "audio": Audio(),
                    "label": ClassLabel(num_classes=50),
                    "category": Value("string"),
                    "coarse_label": ClassLabel(names=ESC50_COARSE_CLASSES),
                    "fold": Value("int32"),
                    "esc10": Value("bool"),
                    "filename": Value("string"),
                }
            ),
            supervised_keys=("audio", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
            license=self.SOURCE["license"],
        )

    def _split_generators(self):
        data_path = download(
            self._source()["assets"]["train"],
            dest_folder=self._raw_download_dir,
        )
        return [SplitGenerator(name=Split.TRAIN, gen_kwargs={"data_path": data_path})]

    def _iter_examples(self, data_path):
        with zipfile.ZipFile(data_path) as archive:
            wav_members = {
                PurePosixPath(name).name: name for name in archive.namelist() if name.lower().endswith(".wav")
            }
            with archive.open("ESC-50-master/meta/esc50.csv") as handle:
                reader = csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8"))
                for idx, row in enumerate(reader):
                    fname = row["filename"].strip()
                    category = row["category"].strip()
                    yield (
                        idx,
                        {
                            "audio": wav_bytes_to_audio(archive.read(wav_members[fname])),
                            "label": int(row["target"]),
                            "category": category,
                            "coarse_label": FINE_TO_COARSE[category],
                            "fold": int(row["fold"]),
                            "esc10": row["esc10"].strip() == "True",
                            "filename": fname,
                        },
                    )
