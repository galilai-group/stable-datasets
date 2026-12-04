"""BirdVox-70k avian flight-call detection dataset."""

import numpy as np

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
from stable_datasets.core.utils import BaseDatasetBuilder, bulk_download


_UNIT_IDS = ("01", "02", "03", "05", "07", "10")
_SAMPLE_RATE = 24000


class BirdVox70k(BaseDatasetBuilder):
    """BirdVox-70k avian flight-call detection dataset.

    Contains 70,804 half-second audio clips (24 kHz) from six autonomous
    recording units near Ithaca, NY, labeled for avian flight-call presence.
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://wp.nyu.edu/birdvox",
        assets={
            f"unit{unit}": DownloadInfo(
                url=f"https://zenodo.org/record/1226427/files/BirdVox-70k_unit{unit}.hdf5?download=1",
                filename=f"BirdVox-70k_unit{unit}.hdf5",
            )
            for unit in _UNIT_IDS
        },
        citation="""@inproceedings{lostanlen2018icassp,
  title={BirdVox-full-night: a dataset and benchmark for avian flight call detection},
  author={Lostanlen, Vincent and Salamon, Justin and Farnsworth, Andrew and Kelling, Steve and Bello, Juan Pablo},
  booktitle={Proc. IEEE ICASSP},
  year={2018},
  month={April}
}""",
    )

    def _info(self):
        return DatasetInfo(
            description="BirdVox-70k: 70,804 half-second 24 kHz clips for avian flight-call detection.",
            features=Features(
                {
                    "audio": Audio(sample_rate=_SAMPLE_RATE),
                    "label": ClassLabel(names=["negative", "positive"]),
                    "recording": Value("int32"),
                    "filename": Value("string"),
                }
            ),
            supervised_keys=("audio", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
        )

    def _split_generators(self):
        assets = self._source()["assets"]
        keys = [f"unit{unit}" for unit in _UNIT_IDS]
        paths = bulk_download([assets[k] for k in keys], dest_folder=self._raw_download_dir)
        return [
            SplitGenerator(
                name=Split.TRAIN,
                gen_kwargs={"unit_paths": list(zip(_UNIT_IDS, paths))},
            )
        ]

    def _iter_examples(self, unit_paths):
        import h5py

        idx = 0
        for unit_id, path in unit_paths:
            with h5py.File(path, "r") as handle:
                waveforms = handle["waveforms"]
                for filename in sorted(waveforms.keys()):
                    wav = np.asarray(waveforms[filename][...], dtype=np.float32)
                    if wav.ndim == 1:
                        wav = wav[:, None]
                    yield (
                        idx,
                        {
                            "audio": {"array": wav, "sample_rate": _SAMPLE_RATE},
                            "label": int(filename[-1]),
                            "recording": int(unit_id),
                            "filename": filename,
                        },
                    )
                    idx += 1
