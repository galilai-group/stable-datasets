"""Shared code for the Bird Audio Detection challenge datasets (freefield1010, Warblr).

Each dataset is a zip of 10-second WAV clips plus a CSV that labels every clip bird / no bird.
"""

from __future__ import annotations

import csv
import zipfile

from stable_datasets.core.schema import (
    ClassLabel,
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Sequence,
    Value,
)
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import bulk_download

from ._audio_utils import wav_bytes_to_series
from ._zip_utils import find_zip_member


def bird_presence_source(audio_url: str, audio_filename: str, metadata_url: str, metadata_filename: str):
    return DatasetSource(
        homepage="http://machine-listening.eecs.qmul.ac.uk/bird-audio-detection-challenge/#downloads",
        assets={
            "audio": DownloadInfo(url=audio_url, filename=audio_filename),
            "metadata": DownloadInfo(url=metadata_url, filename=metadata_filename),
        },
        citation="See dataset homepage.",
    )


def bird_presence_info(builder, description: str) -> DatasetInfo:
    return DatasetInfo(
        description=description,
        features=Features(
            {
                "series": Sequence(Sequence(Value("float32"))),
                "label": ClassLabel(names=["no_bird", "bird"]),
                "recording_id": Value("string"),
                "filename": Value("string"),
            }
        ),
        supervised_keys=("series", "label"),
        homepage=builder.SOURCE["homepage"],
        citation=builder.SOURCE["citation"],
    )


def bird_presence_splits(builder) -> list[SplitGenerator]:
    """A single ``train`` split: the challenge ships these recordings without a held-out partition."""
    source = builder._source()
    audio_path, metadata_path = bulk_download(
        [
            builder._normalize_download_info(source["assets"]["audio"], asset_name="audio"),
            builder._normalize_download_info(source["assets"]["metadata"], asset_name="metadata"),
        ],
        dest_folder=builder._raw_download_dir,
    )
    return [
        SplitGenerator(
            name=Split.TRAIN,
            gen_kwargs={"audio_path": audio_path, "metadata_path": metadata_path, "split": "train"},
        )
    ]


def iter_bird_presence_examples(audio_path, metadata_path):
    with open(metadata_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    with zipfile.ZipFile(audio_path) as archive:
        for row in rows:
            recording_id = str(row.get("itemid", row.get("id", "")))
            filename = f"{recording_id}.wav"
            member = find_zip_member(archive, f"wav/{filename}")
            yield (
                recording_id,
                {
                    "series": wav_bytes_to_series(archive.read(member)),
                    "label": int(row.get("hasbird", row.get("label", 0))),
                    "recording_id": recording_id,
                    "filename": filename,
                },
            )
