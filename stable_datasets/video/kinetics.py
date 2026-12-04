"""Kinetics action-recognition videos from a local ``<split>/<class>/<clip>.mp4`` tree."""

from collections.abc import Iterator
from pathlib import Path

from stable_datasets.core.schema import DatasetInfo, DatasetSource, Features, Value, Version, Video
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder


_EXTENSIONS = (".mp4", ".mkv", ".webm", ".avi", ".mov")
_SPLITS = (("train", Split.TRAIN), ("val", Split.VALIDATION), ("test", Split.TEST))


class Kinetics(BaseDatasetBuilder):
    """Kinetics-400/600/700 clips laid out as ``data_dir/<train|val|test>/<class name>/<clip>.<ext>``.

    The dataset is distributed by third-party mirrors, so ``data_dir=`` is required: download and extract once, then
    ``Kinetics(split="train", data_dir=..., storage=VideoStorage(codec="h264", ...))`` stores the clips as GOP-aligned
    MP4 or restart-JPEG frames and ``ds.loader(...)`` reads random clip windows. Class ids are the sorted class
    folder names across all present splits.
    """

    VERSION = Version("1.0.0")
    SOURCE = DatasetSource(
        homepage="https://github.com/cvdfoundation/kinetics-dataset",
        assets={},
        license="Clip annotations CC BY 4.0; the videos remain under their YouTube owners' terms.",
        citation="""@article{kay2017kinetics,
  title={The Kinetics Human Action Video Dataset},
  author={Kay, Will and Carreira, Joao and Simonyan, Karen and Zhang, Brian and Hillier, Chloe and Vijayanarasimhan, Sudheendra and Viola, Fabio and Green, Tim and Back, Trevor and Natsev, Paul and others},
  journal={arXiv preprint arXiv:1705.06950},
  year={2017}
}""",
    )

    def __init__(self, config_name: str | None = None, data_dir: str | Path | None = None, **kwargs):
        self.data_dir = Path(data_dir).expanduser() if data_dir is not None else None
        super().__init__(config_name=config_name, **kwargs)

    def _info(self) -> DatasetInfo:
        return DatasetInfo(
            description="Kinetics human-action video clips with one class label per clip.",
            features=Features(
                {
                    "video": Video(storage="path", allowed_extensions=_EXTENSIONS),
                    "label": Value("int32"),
                    "class_name": Value("string"),
                    "video_id": Value("string"),
                }
            ),
            supervised_keys=("video", "label"),
            homepage=self.SOURCE["homepage"],
            license=self.SOURCE["license"],
            citation=self.SOURCE["citation"],
        )

    def _split_generators(self) -> list[SplitGenerator]:
        root = self.data_dir
        if root is None or not root.is_dir():
            raise FileNotFoundError(f"Kinetics needs data_dir=<root with train/<class>/<clip>.mp4>, got {root}")
        present = [(name, split) for name, split in _SPLITS if (root / name).is_dir()]
        if not present:
            raise FileNotFoundError(f"No train/, val/ or test/ folder under {root}")
        classes = sorted({c.name for name, _ in present for c in (root / name).iterdir() if c.is_dir()})
        label_map = {name: i for i, name in enumerate(classes)}
        return [
            SplitGenerator(name=split, gen_kwargs={"split_dir": root / name, "label_map": label_map})
            for name, split in present
        ]

    def _iter_examples(self, split_dir: Path, label_map: dict[str, int]) -> Iterator[tuple[str, dict]]:
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for path in sorted(p for p in class_dir.iterdir() if p.suffix.lower() in _EXTENSIONS):
                video_id = f"{class_dir.name}/{path.stem}"
                yield (
                    f"{split_dir.name}/{video_id}",
                    {
                        "video": str(path),
                        "label": label_map[class_dir.name],
                        "class_name": class_dir.name,
                        "video_id": video_id,
                    },
                )
