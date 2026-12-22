import zipfile

from stable_datasets.core.schema import (
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Version,
)
from stable_datasets.core.schema import Image as ImageFeature
from stable_datasets.core.utils import BaseDatasetBuilder, download


class TrashNet(BaseDatasetBuilder):
    """TrashNet waste classification with 2,527 RGB images in six classes.

    Classes contain 403 cardboard, 501 glass, 410 metal, 594 paper,
    482 plastic, and 137 trash images. The resized images are 512 x 384.
    The authors' split lists assign 1,768 images to ``train``, 328 to
    ``validation``, and 431 to ``test``. All six classes are included.

    Homepage: https://github.com/garythung/trashnet
    """

    VERSION = Version("1.0.0")

    DATA_URL = "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"

    SPLIT_URL = (
        "https://raw.githubusercontent.com/garythung/trashnet/"
        "6fa2b878c6c1b4304b91109070ce0edf9279bb31/data/one-indexed-files-notrash_{}.txt"
    )
    # One-based class IDs in the authors' lists differ from the public label order.
    SOURCE_CLASSES = ("glass", "paper", "cardboard", "plastic", "metal", "trash")

    SOURCE = DatasetSource(
        homepage="https://github.com/garythung/trashnet",
        assets={
            "train": DownloadInfo(
                url=DATA_URL,
                filename="trashnet-resized.zip",
            ),
            "validation": DownloadInfo(url=DATA_URL, filename="trashnet-resized.zip"),
            "test": DownloadInfo(
                url=DATA_URL,
                filename="trashnet-resized.zip",
            ),
        },
        citation="""@misc{thung2016trashnet,
    author = {Thung, Gary and Yang, Mindy},
    title = {{TrashNet}: Dataset of Images of Trash},
    year = {2016},
    howpublished = {GitHub repository},
    url = {https://github.com/garythung/trashnet}
}""",
        license="MIT",
    )

    def _info(self):
        return DatasetInfo(
            description=(
                "TrashNet contains images of household waste "
                "in six categories, with the authors' official "
                "train, validation and test splits."
            ),
            features=Features(
                {
                    "image": ImageFeature(),
                    "label": ClassLabel(
                        names=[
                            "cardboard",
                            "glass",
                            "metal",
                            "paper",
                            "plastic",
                            "trash",
                        ]
                    ),
                }
            ),
            supervised_keys=("image", "label"),
            homepage=self.SOURCE["homepage"],
            license=self.SOURCE["license"],
            citation=self.SOURCE["citation"],
        )

    def _split_generators(self):
        generators = super()._split_generators()
        for generator in generators:
            suffix = "val" if generator.name == "validation" else generator.name
            generator.gen_kwargs["manifest"] = download(
                self.SPLIT_URL.format(suffix), dest_folder=generator.gen_kwargs["data_path"].parent
            )
        return generators

    def _generate_examples(self, data_path, split, manifest):
        labels = self.info.features["label"]
        with zipfile.ZipFile(data_path) as archive, manifest.open(encoding="utf-8") as entries:
            for line in entries:
                filename, class_id = line.split()
                class_name = self.SOURCE_CLASSES[int(class_id) - 1]
                key = f"dataset-resized/{class_name}/{filename}"
                yield key, {"image": archive.read(key), "label": labels.str2int(class_name)}
