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


_URL = "https://timeseriesclassification.com/aeon-toolkit/Epilepsy.zip"
# Wayback Machine capture of the same file, used if the archive's server is down.
_FALLBACK = f"https://web.archive.org/web/20250225182932id_/{_URL}"
_CHECKSUM = "sha256:8e5ce818a4989e520aa620f3009621692f06c8e8e73d72ee98cc0dbdee7c10c9"


class Epilepsy(BaseDatasetBuilder):
    """Epilepsy multivariate time series classification dataset from the UEA archive.

    275 recordings of a tri-axial accelerometer on the dominant wrist of six healthy participants, sampled at 16 Hz
    and truncated by the archive to 206 steps. Each recording shows one of four activities: a mimicked epileptic
    seizure, walking, running or sawing. The archive's split puts three participants in ``train`` (137 recordings)
    and the other three in ``test`` (138). Each ``series`` has shape ``(SEQUENCE_LENGTH, NUM_CHANNELS)``.
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://timeseriesclassification.com/description.php?Dataset=Epilepsy",
        assets={
            "train": DownloadInfo(url=_URL, fallbacks=[_FALLBACK], checksum=_CHECKSUM),
            "test": DownloadInfo(url=_URL, fallbacks=[_FALLBACK], checksum=_CHECKSUM),
        },
        citation="""@article{villar2016generalized,
    title={Generalized Models for the Classification of Abnormal Movements in Daily Life and its Applicability to Epilepsy Convulsion Recognition},
    author={Villar, José R. and Vergara, Paula and Menéndez, Manuel and de la Cal, Enrique and González, Víctor M. and Sedano, Javier},
    journal={International Journal of Neural Systems},
    volume={26},
    number={6},
    pages={1650037},
    year={2016}
}"""
        + "\n"
        + UEA_ARCHIVE_CITATION,
        license="CC BY 4.0",
    )

    SEQUENCE_LENGTH = 206
    NUM_CHANNELS = 3
    _CLASSES = ["epilepsy", "running", "sawing", "walking"]

    def _info(self):
        return DatasetInfo(
            description="Tri-axial wrist accelerometer recordings of four activities, one a mimicked epileptic seizure (UEA archive).",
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
        yield from iter_examples(data_path, f"Epilepsy_{split.upper()}.ts", shape, self._CLASSES)
