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
from stable_datasets.core.utils import BaseDatasetBuilder

from ._uea import UEA_ARCHIVE_CITATION, iter_examples


_URL = "https://timeseriesclassification.com/aeon-toolkit/RacketSports.zip"
# Wayback Machine capture of the same file, used if the archive's server is down.
_FALLBACK = f"https://web.archive.org/web/20250224100042id_/{_URL}"
_CHECKSUM = "sha256:230c10f30f6800297313eb9aa77a9c2c8ba0714ce1364d3356cb3c342f69a90a"


class RacketSports(BaseDatasetBuilder):
    """RacketSports multivariate time series classification dataset from the UEA archive.

    303 recordings from a smart watch worn by university students playing badminton or squash: the x, y and z axes
    of its gyroscope and accelerometer (6 channels), sampled at 10 Hz for 3 seconds (30 steps). The task is to tell
    the sport and the stroke: badminton clear or smash, squash forehand or backhand boast. The archive's split has
    151 recordings in ``train`` and 152 in ``test``. Each ``series`` has shape ``(SEQUENCE_LENGTH, NUM_CHANNELS)``.
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://timeseriesclassification.com/description.php?Dataset=RacketSports",
        assets={
            "train": DownloadInfo(url=_URL, fallbacks=[_FALLBACK], checksum=_CHECKSUM),
            "test": DownloadInfo(url=_URL, fallbacks=[_FALLBACK], checksum=_CHECKSUM),
        },
        citation=UEA_ARCHIVE_CITATION,
        license="CC BY 4.0",
    )

    SEQUENCE_LENGTH = 30
    NUM_CHANNELS = 6
    _CLASSES = ["badminton_clear", "badminton_smash", "squash_backhandboast", "squash_forehandboast"]

    def _info(self):
        return DatasetInfo(
            description="Smart watch gyroscope and accelerometer recordings of badminton and squash strokes (UEA archive).",
            features=Features(
                {
                    "series": Sequence(Sequence(Value("float32"))),
                    "label": ClassLabel(names=self._CLASSES),
                }
            ),
            supervised_keys=("series", "label"),
            homepage=self.SOURCE["homepage"],
            citation=self.SOURCE["citation"],
            license=self.SOURCE["license"],
        )

    def _iter_examples(self, data_path, split):
        shape = (self.SEQUENCE_LENGTH, self.NUM_CHANNELS)
        yield from iter_examples(data_path, f"RacketSports_{split.upper()}.ts", shape, self._CLASSES)
