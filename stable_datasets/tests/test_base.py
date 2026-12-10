import gzip
import hashlib
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from stable_datasets.core import utils
from stable_datasets.core.dataset import StableDataset, StableDatasetDict
from stable_datasets.core.schema import (
    DatasetInfo,
    DatasetSource,
    DownloadInfo,
    Features,
    Value,
    Version,
    Video,
    VideoDecodeConfig,
)
from stable_datasets.core.splits import Split, SplitGenerator
from stable_datasets.core.utils import BaseDatasetBuilder


class _TinyLocalBuilder(BaseDatasetBuilder):
    """A tiny local builder used to validate BaseDatasetBuilder return types."""

    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(homepage="https://example.com", citation="TBD", assets={})

    def _info(self):
        return DatasetInfo(features=Features({"x": Value("int32")}))

    def _split_generators(self):
        return [
            SplitGenerator(name=Split.TRAIN, gen_kwargs={"n": 3}),
            SplitGenerator(name=Split.TEST, gen_kwargs={"n": 2}),
        ]

    def _iter_examples(self, n):
        for i in range(n):
            yield i, {"x": i}


class _TinyDynamicSourceBuilder(BaseDatasetBuilder):
    """Validates that BaseDatasetBuilder supports runtime-computed source via _source()."""

    VERSION = Version("0.0.0")

    def _source(self):
        # In real datasets this might depend on self.config; here it's static but computed at runtime.
        return DatasetSource(homepage="https://example.com", citation="TBD", assets={})

    def _info(self):
        return DatasetInfo(features=Features({"x": Value("int32")}))

    def _split_generators(self):
        # Ensure the runtime hook is available and returns an immutable mapping.
        src = self._source()
        assert isinstance(src, Mapping)
        with pytest.raises(TypeError):
            src["homepage"] = "https://mutate.example.com"
        return [
            SplitGenerator(name=Split.TRAIN, gen_kwargs={"n": 1}),
        ]

    def _iter_examples(self, n):
        for i in range(n):
            yield i, {"x": i}


class _TinyVideoBuilder(BaseDatasetBuilder):
    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(homepage="https://example.com", citation="TBD", assets={})

    def __init__(self, video_path, config_name: str | None = None, **kwargs):
        self.video_path = Path(video_path)
        super().__init__(config_name=config_name, **kwargs)

    def _info(self):
        return DatasetInfo(features=Features({"video": Video(storage="path"), "x": Value("int32")}))

    def _split_generators(self):
        return [
            SplitGenerator(name=Split.TRAIN, gen_kwargs={"x": 1}),
            SplitGenerator(name=Split.TEST, gen_kwargs={"x": 2}),
        ]

    def _iter_examples(self, x):
        yield x, {"video": self.video_path, "x": x}


class _TinyBaseSplitBuilder(BaseDatasetBuilder):
    """Uses BaseDatasetBuilder's default _split_generators (SOURCE['assets'] + bulk_download)."""

    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(
        homepage="https://example.com",
        citation="TBD",
        assets={"train": "https://example.com/train.bin", "test": "https://example.com/test.bin"},
    )

    def _info(self):
        return DatasetInfo(features=Features({"x": Value("int32")}))

    def _iter_examples(self, data_path, split):
        # We don't touch data_path; tests monkeypatch bulk_download to avoid network.
        yield f"{split}-0", {"x": 0}


class _TinyFallbackSplitBuilder(BaseDatasetBuilder):
    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(
        homepage="https://example.com",
        citation="TBD",
        assets={
            "train": DownloadInfo(
                url="https://primary.example.com/file.bin",
                fallbacks=["https://mirror.example.com/file.bin"],
                filename="file.bin",
            ),
            "test": DownloadInfo(
                url="https://primary.example.com/file.bin",
                fallbacks=["https://mirror.example.com/file.bin"],
                filename="file.bin",
            ),
        },
    )

    def _info(self):
        return DatasetInfo(features=Features({"x": Value("int32")}))

    def _iter_examples(self, data_path, split):
        yield f"{split}-0", {"x": 0}


class _TinyMixedAssetBuilder(BaseDatasetBuilder):
    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(
        homepage="https://example.com",
        citation="TBD",
        assets={
            "train": "https://example.com/train.bin",
            "test": DownloadInfo(
                url="https://primary.example.com/test.bin",
                fallbacks=["https://mirror.example.com/test.bin"],
            ),
        },
    )

    def _info(self):
        return DatasetInfo(features=Features({"x": Value("int32")}))

    def _iter_examples(self, data_path, split):
        yield f"{split}-0", {"x": 0}


class _TinyArchiveBuilder(BaseDatasetBuilder):
    """One archive asset holds several splits, so asset keys are not split names."""

    VERSION = Version("0.0.0")
    SOURCE = DatasetSource(
        homepage="https://example.com", citation="TBD", assets={"archive": "https://example.com/a.zip"}
    )
    split_generator_calls = 0

    def _info(self):
        return DatasetInfo(features=Features({"x": Value("int32")}))

    def _split_generators(self):
        type(self).split_generator_calls += 1
        archive = utils.bulk_download([self._source()["assets"]["archive"]], dest_folder=self._raw_download_dir)[0]
        return [
            SplitGenerator(name=Split.TRAIN, gen_kwargs={"archive": archive, "n": 3}),
            SplitGenerator(name=Split.TEST, gen_kwargs={"archive": archive, "n": 2}),
        ]

    def _iter_examples(self, archive, n):
        for i in range(n):
            yield i, {"x": i}


def _dummy_builder(**attrs):
    """A BaseDatasetBuilder subclass with a one-int-column schema; ``attrs`` override the class body."""

    def _info(self):
        return DatasetInfo(features=Features({"x": Value("int32")}))

    def _iter_examples(self, data_path, split):
        yield 0, {"x": 0}

    return type("_Dummy", (BaseDatasetBuilder,), {"_info": _info, "_iter_examples": _iter_examples, **attrs})


def test_base_builder_returns_a_dict_without_a_split_and_a_dataset_with_one(tmp_path):
    both = _TinyLocalBuilder(split=None, processed_cache_dir=str(tmp_path))
    assert isinstance(both, StableDatasetDict) and set(both.keys()) == {"train", "test"}
    one = _TinyLocalBuilder(split="train", processed_cache_dir=str(tmp_path))
    assert isinstance(one, StableDataset) and len(one) == 3
    assert one.download()._stable_datasets_processed_cache_dir == tmp_path
    assert [d for d in tmp_path.iterdir() if d.is_dir()]


def test_base_builder_allows_runtime_source_override(tmp_path):
    ds = _TinyDynamicSourceBuilder(split="train", processed_cache_dir=str(tmp_path))
    assert isinstance(ds, StableDataset) and len(ds) == 1


def test_info_defaults_homepage_citation_and_license_from_source_and_keeps_explicit_values():
    class Omits(_TinyLocalBuilder):
        SOURCE = DatasetSource(homepage="https://example.com/h", citation="cite", assets={}, license="MIT")

    class Overrides(Omits):
        def _info(self):
            return DatasetInfo(
                features=Features({"x": Value("int32")}), homepage="https://other.example", license="CC0"
            )

    omitted = object.__new__(Omits)
    omitted.__init__()
    assert (omitted.info.homepage, omitted.info.citation, omitted.info.license) == (
        "https://example.com/h",
        "cite",
        "MIT",
    )
    overridden = object.__new__(Overrides)
    overridden.__init__()
    assert (overridden.info.homepage, overridden.info.citation, overridden.info.license) == (
        "https://other.example",
        "cite",
        "CC0",
    )


def test_base_builder_decode_video_constructor_sugar_and_datasetdict(tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"builder video")

    def decode_fn(ref, config, *, row=None, sample_index=None):
        return f"{row['x']}:{ref.bytes.decode()}"

    config = VideoDecodeConfig(num_frames=1, decode_fn=decode_fn)
    via_constructor = _TinyVideoBuilder(
        video_path, split="train", processed_cache_dir=tmp_path / "processed_a", decode_video=config
    )
    via_method = _TinyVideoBuilder(
        video_path, split="train", processed_cache_dir=tmp_path / "processed_b"
    ).set_video_decode(config)
    assert via_constructor[0]["video"] == via_method[0]["video"] == "1:builder video"

    datasets = _TinyVideoBuilder(video_path, split=None, processed_cache_dir=tmp_path / "all", decode_video=config)
    assert datasets["train"][0]["video"] == "1:builder video" and datasets["test"][0]["video"] == "2:builder video"
    with pytest.raises(ValueError, match="must exist and be a Video feature"):
        _TinyLocalBuilder(split="train", processed_cache_dir=tmp_path, decode_video=config)


@pytest.fixture
def downloaded_urls(tmp_path, monkeypatch):
    """Replaces ``bulk_download`` with a fake that records the (deduplicated) specs it was asked for."""
    seen = {}

    def fake(urls, dest_folder, checksums=None):
        urls = list(urls)
        seen.update(urls=urls, dest_folder=str(dest_folder))
        return [tmp_path / f"fake_{i}.bin" for i in range(len(urls))]

    monkeypatch.setattr(utils, "bulk_download", fake)
    return seen


def test_base_builder_passes_download_dir_to_bulk_download(tmp_path, downloaded_urls):
    download_dir = tmp_path / "raw_downloads"
    _TinyBaseSplitBuilder(
        split="train", processed_cache_dir=str(tmp_path / "processed"), download_dir=str(download_dir)
    ).download()
    assert downloaded_urls["dest_folder"] == str(download_dir)


@pytest.mark.parametrize(
    ("builder", "kinds", "fallbacks"),
    [
        (_dummy_builder(VERSION=Version("0.0.0"), SOURCE=_TinyBaseSplitBuilder.SOURCE), 2, [[], []]),
        (_TinyFallbackSplitBuilder, 1, [["https://mirror.example.com/file.bin"]]),
        (_TinyMixedAssetBuilder, 2, [[], ["https://mirror.example.com/test.bin"]]),
    ],
    ids=["plain", "duplicate-fallback-spec", "mixed"],
)
def test_base_builder_normalizes_and_deduplicates_asset_specs(tmp_path, downloaded_urls, builder, kinds, fallbacks):
    inst = object.__new__(builder)
    inst._raw_download_dir = tmp_path
    inst.__init__()
    inst._split_generators()
    specs = downloaded_urls["urls"]
    assert len(specs) == kinds and all(isinstance(spec, DownloadInfo) for spec in specs)
    assert [spec.fallbacks for spec in specs] == fallbacks


def test_base_builder_dedupes_one_url_shared_by_splits_and_maps_val_to_validation(tmp_path, downloaded_urls):
    shared = SimpleNamespace(url="https://example.com/file.bin")
    source = DatasetSource(
        homepage="https://example.com",
        citation="TBD",
        assets={"val": shared.url, "test": shared.url},
    )
    inst = object.__new__(_dummy_builder(VERSION=Version("0.0.0"), SOURCE=source))
    inst._raw_download_dir = tmp_path
    inst.__init__()
    splits = inst._split_generators()
    assert [d.url for d in downloaded_urls["urls"]] == [shared.url]
    assert {g.name for g in splits} == {Split.VALIDATION, Split.TEST}


def test_base_builder_rejects_invalid_declarations(tmp_path):
    with pytest.raises(TypeError):
        _dummy_builder(SOURCE=_TinyBaseSplitBuilder.SOURCE)  # no VERSION
    with pytest.raises(TypeError):
        _dummy_builder(VERSION=Version("0.0.0"))  # neither SOURCE nor _source()
    with pytest.raises(TypeError, match="DatasetSource"):
        _dummy_builder(VERSION=Version("0.0.0"), SOURCE={"homepage": "https://example.com", "citation": "TBD"})
    bad = _dummy_builder(
        VERSION=Version("0.0.0"), _source=lambda self: {"homepage": "x", "citation": "y", "assets": {}}
    )
    with pytest.raises(TypeError):
        bad(split="train", processed_cache_dir=str(tmp_path))
    empty = _dummy_builder(
        VERSION=Version("0.0.0"), SOURCE=DatasetSource(homepage="https://example.com", citation="TBD", assets={})
    )
    with pytest.raises(ValueError):
        empty(split="train", processed_cache_dir=str(tmp_path)).download()


def test_dataset_source_validates_its_fields():
    good = {"homepage": "https://example.com", "citation": "TBD", "assets": {}}
    DatasetSource(**good)
    for bad in (
        {"homepage": ""},
        {"citation": ""},
        {"homepage": 123},
        {"assets": "not-a-dict"},
        {"assets": {"train": 5}},
    ):
        with pytest.raises(TypeError):
            DatasetSource(**{**good, **bad})
    with pytest.raises(TypeError):
        DatasetSource(homepage="https://example.com", assets={})


def test_cache_dirs_follow_the_env_var_and_default_to_the_home_directory(monkeypatch):
    monkeypatch.delenv(utils.CACHE_DIR_ENV_VAR, raising=False)
    assert utils._get_cache_dir() == utils.DEFAULT_CACHE_DIR
    assert utils._default_dest_folder() == Path.home() / ".stable-datasets" / "downloads"
    assert utils._default_processed_cache_dir() == Path.home() / ".stable-datasets" / "processed"
    monkeypatch.setenv(utils.CACHE_DIR_ENV_VAR, "/tmp/custom_stable")
    assert utils._get_cache_dir() == "/tmp/custom_stable"
    assert utils._default_dest_folder() == Path("/tmp/custom_stable") / "downloads"
    assert utils._default_processed_cache_dir() == Path("/tmp/custom_stable") / "processed"
    monkeypatch.setenv(utils.CACHE_DIR_ENV_VAR, "~/my_datasets_cache")
    assert utils._default_dest_folder() == Path.home() / "my_datasets_cache" / "downloads"


class _ScriptedResponse:
    """A ``requests`` response; ``body`` is what the server sent, ``decoded`` what ``iter_content`` would give."""

    def __init__(self, status_code, body=b"", headers=None, decoded=None):
        self.status_code, self.body, self.decoded = status_code, body, decoded
        self.headers = {"content-length": str(len(body)), **(headers or {})}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def iter_content(self, chunk_size=8192):
        return iter([self.body if self.decoded is None else self.decoded])

    @property
    def raw(self):
        body = self.body
        return SimpleNamespace(stream=lambda *args, **kwargs: iter([body]))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


class _ScriptedSession:
    """Plays the scripted responses (or raises the scripted errors) in order, recording each request."""

    def __init__(self, script):
        self.script = list(script)
        self.urls, self.requests = [], []
        self.headers = {}

    def get(self, url, headers=None, **kwargs):
        self.urls.append(url)
        self.requests.append(dict(headers or {}))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


URL = "https://example.com/file.bin"
COMPLETE = b"complete-file"


def _download(tmp_path, script, *, partial=None, url=URL, **kwargs):
    """Run ``download`` against scripted responses; ``partial`` pre-creates the ``.tmp`` file of an earlier attempt."""
    if partial is not None:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
        (tmp_path / f"file.{digest}.bin.tmp").write_bytes(partial)
    session = _ScriptedSession(script)
    with patch("stable_datasets.core.utils.requests.Session", return_value=session):
        return utils.download(url, dest_folder=tmp_path, progress_bar=False, **kwargs), session


def _http_error(status):
    return requests.HTTPError(f"{status} error", response=MagicMock(status_code=status))


@pytest.fixture
def no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(utils.time, "sleep", sleeps.append)
    return sleeps


def test_download_resumes_with_a_range_header_and_restarts_when_the_server_ignores_it(tmp_path):
    result, session = _download(tmp_path, [_ScriptedResponse(200, b"fullcontent")], partial=b"partial")
    assert session.requests == [{"Range": "bytes=7-"}]
    assert result.read_bytes() == b"fullcontent", "a 200 answer replaces the partial file instead of appending"


def test_download_keeps_bytes_of_content_encoded_file(tmp_path):
    sent = gzip.compress(b"tar archive contents " * 50)
    response = _ScriptedResponse(200, sent, {"content-encoding": "gzip"}, decoded=b"decompressed")
    result, session = _download(tmp_path, [response])
    assert result.read_bytes() == sent and result.with_suffix(result.suffix + ".lock").exists()
    assert session.headers["Accept-Encoding"] == "identity"


def test_download_403_is_host_unreachable(tmp_path):
    # Like a 429, a 403 usually means the host is turning automated downloads away.
    with patch.object(utils, "_DOWNLOAD_ATTEMPTS", 1):
        with pytest.raises(utils.HostUnreachableError, match="Failed to download from all candidate URLs"):
            _download(tmp_path, [_http_error(403)])


def test_download_416_on_a_complete_tmp_validates_and_renames(tmp_path):
    checksum = f"sha256:{hashlib.sha256(COMPLETE).hexdigest()}"
    script = [_ScriptedResponse(416, headers={"content-range": "bytes */13"})]
    result, session = _download(tmp_path, script, partial=COMPLETE, checksum=checksum)
    assert result.read_bytes() == COMPLETE and session.requests == [{"Range": "bytes=13-"}]
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("partial", [COMPLETE, b"corrupt-bytes"], ids=["good", "corrupt"])
def test_download_416_without_a_total_validates_the_checksum(tmp_path, partial):
    checksum = f"sha256:{hashlib.sha256(COMPLETE).hexdigest()}"
    if partial == COMPLETE:
        assert (
            _download(tmp_path, [_ScriptedResponse(416)], partial=partial, checksum=checksum)[0].read_bytes()
            == COMPLETE
        )
    else:
        with pytest.raises(ValueError, match="Checksum mismatch"):
            _download(tmp_path, [_ScriptedResponse(416)], partial=partial, checksum=checksum)
    assert not list(tmp_path.glob("*.tmp"))


def test_download_416_on_a_stale_tmp_restarts(tmp_path, no_sleep):
    script = [_ScriptedResponse(416, headers={"content-range": "bytes */13"}), _ScriptedResponse(200, COMPLETE)]
    result, session = _download(tmp_path, script, partial=b"stale-bytes-longer-than-file")
    assert result.read_bytes() == COMPLETE and session.requests == [{"Range": "bytes=28-"}, {}]


def test_download_uses_the_fallback_url_and_validates_its_checksum(tmp_path):
    fallback = "https://mirror.example.com/file.bin"
    checksum = f"sha256:{hashlib.sha256(COMPLETE).hexdigest()}"
    script = [RuntimeError("primary down"), _ScriptedResponse(200, COMPLETE)]
    result, session = _download(tmp_path, script, fallbacks=[fallback], checksum=checksum)
    assert session.urls == [URL, fallback] and result.read_bytes() == COMPLETE


def test_a_checksum_mismatch_deletes_the_file_and_raises(tmp_path):
    with pytest.raises(ValueError, match="Checksum mismatch"):
        _download(tmp_path, [_ScriptedResponse(200, COMPLETE)], checksum=f"sha256:{'0' * 64}")
    assert [p for p in tmp_path.iterdir() if p.suffix != ".lock"] == []


@pytest.mark.parametrize(
    ("errors", "unreachable"),
    [
        ([requests.ConnectionError("no route"), _http_error(503)], True),
        ([requests.ConnectionError("no"), _http_error(404)], False),
    ],
    ids=["network-errors", "404-means-wrong-url"],
)
def test_download_classifies_the_failure_of_every_candidate(tmp_path, errors, unreachable):
    fallback = "https://mirror.example.com/file.bin"
    with patch.object(
        utils, "_DOWNLOAD_ATTEMPTS", 1
    ):  # one attempt per URL: this is about classification, not retries
        with pytest.raises(RuntimeError, match="Failed to download from all candidate URLs") as excinfo:
            _download(tmp_path, errors, fallbacks=[fallback])
    assert isinstance(excinfo.value, utils.HostUnreachableError) == unreachable


def test_download_retries_transient_errors_with_backoff_but_not_client_errors(tmp_path, no_sleep):
    script = [requests.ConnectionError("reset"), _ScriptedResponse(503), _ScriptedResponse(200, b"payload")]
    result, _ = _download(tmp_path, script)
    assert result.read_bytes() == b"payload" and no_sleep == [1.0, 2.0]
    no_sleep.clear()
    with pytest.raises(RuntimeError, match="Failed to download from all candidate URLs"):
        _, session = _download(tmp_path, [_ScriptedResponse(404)], url="https://example.com/g.bin")
    assert no_sleep == []


@pytest.fixture
def archive_builder(tmp_path, monkeypatch):
    downloads = []

    def _fake_bulk_download(urls, dest_folder, checksums=None):
        urls = list(urls)
        downloads.extend(urls)
        return [tmp_path / "a.zip" for _ in urls]

    monkeypatch.setattr(utils, "bulk_download", _fake_bulk_download)
    monkeypatch.setattr(_TinyArchiveBuilder, "split_generator_calls", 0)
    return downloads


def test_split_manifest_skips_download_on_cached_load_and_builds_only_the_requested_split(tmp_path, archive_builder):
    first = _TinyArchiveBuilder(split="train", processed_cache_dir=tmp_path)
    assert len(first) == 3 and _TinyArchiveBuilder.split_generator_calls == 1
    cache_dirs = sorted(p.name for p in tmp_path.iterdir() if p.is_dir())
    assert len(cache_dirs) == 1 and "_train_" in cache_dirs[0]
    _TinyArchiveBuilder(split="train", processed_cache_dir=tmp_path)
    assert _TinyArchiveBuilder.split_generator_calls == 1
    _TinyArchiveBuilder(split="test", processed_cache_dir=tmp_path).download()
    assert _TinyArchiveBuilder.split_generator_calls == 2
    both = _TinyArchiveBuilder(split=None, processed_cache_dir=tmp_path)
    assert _TinyArchiveBuilder.split_generator_calls == 2 and len(both["train"]) == 3 and len(archive_builder) == 2
    with pytest.raises(ValueError, match="Split 'validation' not found.*splits.json"):
        _TinyArchiveBuilder(split="validation", processed_cache_dir=tmp_path)
    assert _TinyArchiveBuilder.split_generator_calls == 2
