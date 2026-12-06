from stable_datasets.core.schema import Version
from stable_datasets.core.utils import BaseDatasetBuilder

from ._bird_presence import bird_presence_info, bird_presence_source, bird_presence_splits, iter_bird_presence_examples


class Warblr(BaseDatasetBuilder):
    """Warblr bird-presence classification dataset."""

    VERSION = Version("1.0.0")
    SOURCE = bird_presence_source(
        audio_url="https://archive.org/download/warblrb10k_public/warblrb10k_public_wav.zip",
        audio_filename="warblrb10k_public_wav.zip",
        metadata_url="https://ndownloader.figshare.com/files/6035817",
        metadata_filename="warblrb10k_public_metadata.csv",
    )

    def _info(self):
        return bird_presence_info(self, "Warblr binary bird-presence audio classification dataset.")

    def _split_generators(self):
        return bird_presence_splits(self)

    def _iter_examples(self, audio_path, metadata_path, split):
        return iter_bird_presence_examples(audio_path, metadata_path)
