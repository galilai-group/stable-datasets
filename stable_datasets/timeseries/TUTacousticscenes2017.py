"""TUT Acoustic Scenes 2017 audio scene classification dataset."""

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
    Sequence,
    Value,
    Version,
)
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder, bulk_download

from ._audio_utils import wav_bytes_to_audio


TUT_CLASSES = [
    "metro_station",
    "office",
    "park",
    "residential_area",
    "train",
    "tram",
    "library",
    "home",
    "grocery_store",
    "forest_path",
    "city_center",
    "car",
    "cafe/restaurant",
    "bus",
    "beach",
]
_CLASS_TO_IDX = {name: i for i, name in enumerate(TUT_CLASSES)}

_DEV_AUDIO_KEYS = [f"dev_audio_{u}" for u in range(1, 11)]
_EVAL_AUDIO_KEYS = [f"eval_audio_{u}" for u in range(1, 5)]


def _build_assets() -> dict[str, DownloadInfo]:
    assets = {
        f"dev_audio_{u}": DownloadInfo(
            url=f"https://zenodo.org/record/400515/files/TUT-acoustic-scenes-2017-development.audio.{u}.zip",
            filename=f"TUT-acoustic-scenes-2017-development.audio.{u}.zip",
        )
        for u in range(1, 11)
    }
    assets.update(
        {
            f"eval_audio_{u}": DownloadInfo(
                url=f"https://zenodo.org/record/1040168/files/TUT-acoustic-scenes-2017-evaluation.audio.{u}.zip",
                filename=f"TUT-acoustic-scenes-2017-evaluation.audio.{u}.zip",
            )
            for u in range(1, 5)
        }
    )
    assets["dev_meta"] = DownloadInfo(
        url="https://zenodo.org/record/400515/files/TUT-acoustic-scenes-2017-development.meta.zip",
        filename="TUT-acoustic-scenes-2017-development.meta.zip",
    )
    assets["eval_meta"] = DownloadInfo(
        url="https://zenodo.org/record/1040168/files/TUT-acoustic-scenes-2017-evaluation.meta.zip",
        filename="TUT-acoustic-scenes-2017-evaluation.meta.zip",
    )
    return assets


class TUTAcousticScenes2017(BaseDatasetBuilder):
    """TUT Acoustic Scenes 2017 15-class acoustic scene classification dataset.

    Contains 10-second audio segments recorded across 15 acoustic scenes,
    partitioned into development (``train``, with 4-fold cross-validation
    membership flags) and evaluation (``test``) sets.
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://zenodo.org/record/400515",
        assets=_build_assets(),
        citation="""@inproceedings{mesaros2017dcase,
  title={DCASE 2017 Challenge Setup: Tasks, Datasets and Baseline System},
  author={Mesaros, Annamaria and Heittola, Toni and Diment, Aleksandr and Elizalde, Benjamin and Shah, Ankit and Vincent, Emmanuel and Raj, Bhiksha and Virtanen, Tuomas},
  booktitle={Proceedings of the Detection and Classification of Acoustic Scenes and Events 2017 Workshop (DCASE2017)},
  year={2017}
}""",
    )

    def _info(self):
        return DatasetInfo(
            description="TUT Acoustic Scenes 2017: 10-second recordings across 15 acoustic scenes.",
            features=Features(
                {
                    "audio": Audio(),
                    "label": ClassLabel(names=TUT_CLASSES),
                    "train_folds": Sequence(Value("bool")),
                    "filename": Value("string"),
                }
            ),
            supervised_keys=("audio", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _split_generators(self):
        assets = self._source()["assets"]
        keys = list(assets.keys())
        paths = dict(zip(keys, bulk_download([assets[k] for k in keys], dest_folder=self._raw_download_dir)))
        return [
            SplitGenerator(
                name=Split.TRAIN,
                gen_kwargs={
                    "audio_paths": [paths[k] for k in _DEV_AUDIO_KEYS],
                    "meta_path": paths["dev_meta"],
                    "split": "train",
                },
            ),
            SplitGenerator(
                name=Split.TEST,
                gen_kwargs={
                    "audio_paths": [paths[k] for k in _EVAL_AUDIO_KEYS],
                    "meta_path": paths["eval_meta"],
                    "split": "test",
                },
            ),
        ]

    def _iter_examples(self, audio_paths, meta_path, split):
        labels_by_name: dict[str, int] = {}
        train_folds_by_name: dict[str, list[bool]] = {}

        with zipfile.ZipFile(meta_path) as meta_zip:
            for member in sorted(meta_zip.namelist()):
                if split == "train":
                    if "train" not in member and "evaluate" not in member:
                        continue
                    stem = PurePosixPath(member).stem
                    is_train_fold = "train" in stem
                    fold_idx = int(stem.split("_")[0][-1]) - 1 if is_train_fold else None
                    for line in io.TextIOWrapper(meta_zip.open(member), encoding="utf-8"):
                        parts = line.strip().split("\t")
                        if len(parts) < 2:
                            continue
                        fname = PurePosixPath(parts[0]).name
                        labels_by_name.setdefault(fname, _CLASS_TO_IDX[parts[1]])
                        flags = train_folds_by_name.setdefault(fname, [False, False, False, False])
                        if fold_idx is not None and 0 <= fold_idx < 4:
                            flags[fold_idx] = True
                else:
                    if "evaluate.txt" not in member:
                        continue
                    for line in io.TextIOWrapper(meta_zip.open(member), encoding="utf-8"):
                        parts = line.strip().split("\t")
                        if len(parts) < 2:
                            continue
                        fname = PurePosixPath(parts[0]).name
                        labels_by_name[fname] = _CLASS_TO_IDX[parts[1]]

        idx = 0
        for audio_path in audio_paths:
            with zipfile.ZipFile(audio_path) as audio_zip:
                for member in sorted(audio_zip.namelist()):
                    if not member.lower().endswith(".wav"):
                        continue
                    fname = PurePosixPath(member).name
                    if fname not in labels_by_name:
                        continue
                    yield (
                        idx,
                        {
                            "audio": wav_bytes_to_audio(audio_zip.read(member)),
                            "label": labels_by_name[fname],
                            "train_folds": train_folds_by_name.get(fname, [False, False, False, False]),
                            "filename": fname,
                        },
                    )
                    idx += 1
