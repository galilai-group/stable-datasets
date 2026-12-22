"""FrameStore's store format check.

pytest stable_datasets/tests/storage/test_frame_store.py
"""

import json

import pytest

from stable_datasets.storage._frame_store import FORMAT, FORMAT_KEY, store_format


def test_store_format():
    import pyarrow as pa

    cols = [pa.field("frame", pa.large_binary())]
    assert store_format(pa.schema(cols)) is None  # no seg_len: an MP4 store
    seg = cols + [pa.field("seg_len", pa.binary())]
    assert store_format(pa.schema(seg)) == 1  # built before the format was recorded
    newer = {FORMAT_KEY: json.dumps({"format": FORMAT + 1}).encode()}
    with pytest.raises(ValueError, match="newer"):
        store_format(pa.schema(seg, metadata=newer))
