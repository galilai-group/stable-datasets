"""``codec.prepare(raw, **opts)``: one hook per codec, validated when built, JSON-describable, chain-aware."""

from __future__ import annotations

import io
import json
import shutil

import numpy as np
import pytest
from PIL import Image as PILImage

from stable_datasets.codecs import (
    AudioPrep,
    ImagePrep,
    Prep,
    RestartJpeg,
    SeriesPrep,
    TextPrep,
    VideoPrep,
    VolumePrep,
    jpeg_restart,
    prep_class,
    prep_classes,
)
from stable_datasets.core.schema import Audio, Image, Series, Text, Value, Video


def _rgb(h=60, w=100, seed=0) -> np.ndarray:
    return (np.random.RandomState(seed).rand(h, w, 3) * 255).astype(np.uint8)


def _jpeg(arr, quality=92, subsampling=2) -> bytes:
    out = io.BytesIO()
    PILImage.fromarray(arr).save(out, "JPEG", quality=quality, subsampling=subsampling)
    return out.getvalue()


def _decode(data: bytes) -> np.ndarray:
    return np.asarray(PILImage.open(io.BytesIO(data)).convert("RGB"))


def _is_restart_coded(data: bytes, interval: int = 1) -> bool:
    buf = np.frombuffer(data, np.uint8)
    off = np.array([0, len(buf)], np.int64)
    info = jpeg_restart.probe(buf, off)
    _, _, ok = jpeg_restart.segment_lengths(buf, off, info)
    return bool(ok.all())


# -- registry -------------------------------------------------------------------------------------------------------


def test_every_media_feature_has_a_prep():
    assert prep_classes() == {
        "Image": ImagePrep,
        "Audio": AudioPrep,
        "Series": SeriesPrep,
        "Text": TextPrep,
        "Video": VideoPrep,
        "Volume": VolumePrep,
    }
    assert prep_class(Image()) is ImagePrep and prep_class(Audio()) is AudioPrep
    assert prep_class(Series("float32")) is SeriesPrep and prep_class(Text()) is TextPrep
    assert prep_class(Video()) is VideoPrep and prep_class(Value("int32")) is None


def test_prepare_is_a_classmethod_on_each_codec_family():
    raw = _jpeg(_rgb())
    assert RestartJpeg.prepare(raw, max_side=32) == ImagePrep.prepare(raw, max_side=32)


@pytest.mark.parametrize(
    ("cls", "opts"),
    [
        (ImagePrep, {"max_side": 8}),
        (AudioPrep, {"sample_rate": 8000, "mono": True}),
        (SeriesPrep, {"window": 4, "stride": 2}),
        (TextPrep, {"tokenizer": len}),
        (VideoPrep, {"fps": 2.0}),
    ],
)
def test_describe_is_json_and_names_the_feature(cls, opts):
    prep = cls.build(**opts)
    described = prep.describe()
    assert json.loads(json.dumps(described)) == described and described["kind"] == cls.feature
    for key, value in opts.items():
        if key != "tokenizer":
            assert described[key] == value


@pytest.mark.parametrize("cls", [ImagePrep, AudioPrep, SeriesPrep, TextPrep, VideoPrep])
def test_unknown_options_name_the_feature_and_the_valid_ones(cls):
    with pytest.raises(ValueError, match=rf"unknown {cls.feature} option\(s\) \['bogus'\]; valid options: \["):
        cls.build(bogus=1)


# -- image ------------------------------------------------------------------------------------------------------------


def test_image_resize_bounds_the_longest_side_and_keeps_the_aspect():
    out = ImagePrep.prepare(_jpeg(_rgb(60, 100)), max_side=50)
    assert _decode(out).shape == (30, 50, 3) and _is_restart_coded(out)


def test_image_never_upscales():
    raw = _jpeg(_rgb(30, 40))
    assert _decode(ImagePrep.prepare(raw, max_side=500)).shape == (30, 40, 3)


def test_image_max_size_box_and_square_shorthand():
    raw = _jpeg(_rgb(60, 100))
    assert _decode(ImagePrep.prepare(raw, max_size=(20, 20))).shape == (12, 20, 3)
    assert _decode(ImagePrep.prepare(raw, max_size=20)).shape == (12, 20, 3)
    assert ImagePrep.build(max_size=[20, 30]).describe()["max_size"] == [20, 30]


def test_image_without_resize_recodes_a_jpeg_losslessly():
    raw = _jpeg(_rgb(48, 64))
    out = ImagePrep.prepare(raw)
    assert _is_restart_coded(out)
    assert np.array_equal(_decode(out), _decode(raw)), "restart markers must not change a single pixel"


def test_image_quality_reencodes_and_shrinks():
    raw = _jpeg(_rgb(64, 64), quality=98)
    small = ImagePrep.prepare(raw, quality=30)
    assert len(small) < len(raw) and _is_restart_coded(small)


def test_image_accepts_png_bytes_arrays_and_pil_images(tmp_path):
    arr = _rgb(40, 50)
    png = io.BytesIO()
    PILImage.fromarray(arr).save(png, "PNG")
    path = tmp_path / "x.png"
    path.write_bytes(png.getvalue())
    for raw in (png.getvalue(), arr, PILImage.fromarray(arr), path, str(path)):
        out = ImagePrep.prepare(raw, max_side=25)
        assert _decode(out).shape == (20, 25, 3)


def test_image_restart_interval_is_honored():
    raw = _jpeg(_rgb(64, 64))
    assert _is_restart_coded(ImagePrep.prepare(raw, restart_interval=1))
    out = ImagePrep.prepare(raw, restart_interval=4)
    assert np.array_equal(_decode(out), _decode(raw))
    assert not _is_restart_coded(out)


def test_image_gray_and_rgba_become_rgb():
    gray = PILImage.fromarray(_rgb(20, 20)[..., 0])
    rgba = PILImage.fromarray(np.dstack([_rgb(20, 20), np.full((20, 20), 255, np.uint8)]))
    for img in (gray, rgba):
        assert _decode(ImagePrep.prepare(img, max_side=10)).shape == (10, 10, 3)


@pytest.mark.parametrize(
    ("opts", "match"),
    [
        ({"max_side": 0}, "max_side must be a positive int"),
        ({"max_side": -4}, "max_side must be a positive int"),
        ({"max_side": 1.5}, "max_side must be a positive int"),
        ({"max_side": True}, "max_side must be a positive int"),
        ({"max_size": (1, 2, 3)}, "max_size must be an int or"),
        ({"max_size": (0, 8)}, "max_size must be a positive int"),
        ({"max_side": 8, "max_size": 8}, "max_side or max_size, not both"),
        ({"quality": 0}, r"quality must be an int in \[1, 100\]"),
        ({"quality": 101}, r"quality must be an int in \[1, 100\]"),
        ({"quality": 50.5}, r"quality must be an int in \[1, 100\]"),
        ({"restart_interval": 0}, "restart_interval must be a positive int"),
    ],
)
def test_image_options_are_validated_before_any_data_is_read(opts, match):
    with pytest.raises(ValueError, match=match):
        ImagePrep.build(**opts)


def test_image_chain_checks():
    first = ImagePrep.build(max_side=32).describe()
    assert ImagePrep.build(max_side=64).check_chain(first)[0].startswith("asked for a longest side of 64px")
    assert any("already JPEG-compressed" in m for m in ImagePrep.build(max_side=16).check_chain(first))
    assert ImagePrep.build(max_side=32).check_chain(first) == []
    assert ImagePrep.build().check_chain(first) == []
    assert ImagePrep.build(max_side=16).check_chain(ImagePrep.build().describe()) == []


# -- audio ------------------------------------------------------------------------------------------------------------


def test_audio_resamples_and_keeps_the_pitch_length():
    t = np.arange(16000) / 16000
    wave = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    out = AudioPrep.prepare({"array": wave, "sample_rate": 16000}, sample_rate=8000)
    assert out["sample_rate"] == 8000 and out["array"].shape == (8000,) and out["array"].dtype == np.float32
    spectrum = np.abs(np.fft.rfft(out["array"]))
    assert abs(int(spectrum.argmax()) - 440) <= 1


def test_audio_mono_averages_channels_on_either_layout():
    left, right = np.ones(100, np.float32), -np.ones(100, np.float32) * 0.5
    for stacked in (np.stack([left, right], 1), np.stack([left, right], 0)):
        out = AudioPrep.prepare({"array": stacked, "sample_rate": 100}, mono=True)
        assert out["array"].shape == (100,) and np.allclose(out["array"], 0.25)


def test_audio_pcm16_round_trip_and_bare_arrays():
    wave = np.linspace(-1, 1, 64, dtype=np.float32)
    pcm = AudioPrep.prepare(wave, dtype="int16", source_rate=64)
    assert pcm["array"].dtype == np.int16 and pcm["sample_rate"] == 64 and pcm["array"][-1] == 32767
    assert AudioPrep.prepare(wave, mono=True)["array"].shape == (64,)


def test_audio_errors():
    with pytest.raises(ValueError, match="bare array has no sample rate"):
        AudioPrep.prepare(np.zeros(8, np.float32), sample_rate=4)
    with pytest.raises(ValueError, match=r"audio must be \(T,\) or 2D"):
        AudioPrep.prepare({"array": np.zeros((2, 2, 2)), "sample_rate": 8})
    with pytest.raises(ValueError, match="dtype must be one of"):
        AudioPrep.build(dtype="float16")
    with pytest.raises(ValueError, match="sample_rate must be a positive int"):
        AudioPrep.build(sample_rate=0)


def test_audio_output_feature_declares_the_new_rate():
    assert AudioPrep.build(sample_rate=8000).output_feature(Audio(sample_rate=16000)).sample_rate == 8000


# -- series ---------------------------------------------------------------------------------------------------------------


def test_series_windows_and_stride():
    x = np.arange(100, dtype=np.float32).reshape(100, 1)
    out = SeriesPrep.prepare(x, window=20, stride=10)
    assert out.shape == (9, 20, 1) and out[1, 0, 0] == 10 and out[-1, -1, 0] == 99


def test_series_lowpass_removes_high_frequencies_without_phase_shift():
    t = np.arange(500) / 100
    slow, fast = np.sin(2 * np.pi * 1 * t), np.sin(2 * np.pi * 40 * t)
    out = SeriesPrep.prepare((slow + fast).astype(np.float32), lowpass=5, fs=100)
    assert np.abs(out[50:-50] - slow[50:-50]).max() < 0.05


def test_series_highpass_removes_the_trend():
    t = np.arange(500) / 100
    out = SeriesPrep.prepare((t * 3 + np.sin(2 * np.pi * 20 * t)).astype(np.float32), highpass=5, fs=100)
    assert abs(out[100:-100].mean()) < 0.1


def test_series_dtype():
    assert SeriesPrep.prepare(np.arange(8, dtype=np.float64), dtype="float32").dtype == np.float32
    assert SeriesPrep.build(dtype="float16").output_feature(Series("float32")).dtype == "float16"


@pytest.mark.parametrize(
    ("opts", "match"),
    [
        ({"lowpass": 5}, "pass fs="),
        ({"lowpass": 5, "fs": -1}, "fs must be positive"),
        ({"lowpass": 80, "fs": 100}, "must be in"),
        ({"lowpass": 5, "highpass": 9, "fs": 100}, "must be below lowpass"),
        ({"stride": 4}, "stride needs window"),
        ({"window": 0}, "window must be a positive int"),
        ({"lowpass": 5, "fs": 100, "order": 0}, "order must be a positive int"),
    ],
)
def test_series_options_are_validated(opts, match):
    with pytest.raises(ValueError, match=match):
        SeriesPrep.build(**opts)


def test_series_shorter_than_the_window_is_an_error():
    with pytest.raises(ValueError, match="shorter than window=50"):
        SeriesPrep.prepare(np.zeros(10, np.float32), window=50)


# -- text -------------------------------------------------------------------------------------------------------------------


def _chars(text: str) -> list[int]:
    return [ord(c) for c in text]


def test_text_tokenizer_forms():
    class WithEncode:
        name = "chars"
        vocab_size = 256
        eos_token_id = 0

        def encode(self, text):
            return _chars(text)

    assert TextPrep.prepare("hi", tokenizer=_chars).tolist() == [104, 105]
    out = TextPrep.prepare("hi", tokenizer=WithEncode(), add_eos=True)
    assert out.tolist() == [104, 105, 0] and out.dtype == np.uint16


def test_text_max_tokens_keeps_room_for_eos_and_dtype_follows_vocab():
    out = TextPrep.prepare("abcdef", tokenizer=_chars, vocab_size=1 << 20, max_tokens=4, add_eos=True, eos_token_id=1)
    assert out.tolist() == [97, 98, 99, 1] and out.dtype == np.uint32
    assert TextPrep.prepare("a", tokenizer=_chars).dtype == np.int64


def test_text_output_feature_is_tokens():
    feature = TextPrep.build(tokenizer=_chars, vocab_size=300).output_feature(Text())
    assert type(feature).__name__ == "Tokens" and feature.vocab_size == 300


@pytest.mark.parametrize(
    ("opts", "match"),
    [
        ({}, "needs tokenizer="),
        ({"tokenizer": _chars, "add_eos": True}, "needs eos_token_id="),
        ({"tokenizer": _chars, "max_tokens": 0}, "max_tokens must be positive"),
        ({"tokenizer": _chars, "compression": "rot13"}, "compression must be one of"),
        ({"tokenizer": _chars, "chunk_size": 0}, "chunk_size must be positive"),
    ],
)
def test_text_options_are_validated(opts, match):
    with pytest.raises(ValueError, match=match):
        TextPrep.build(**opts)


def test_text_tokenizer_of_the_wrong_type():
    with pytest.raises(TypeError, match="tokenizer must be a name"):
        TextPrep.build(tokenizer=3)


# -- video ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "opts",
    [{"format": "gif"}, {"fps": -1.0}, {"short_edge": 0}, {"keyint": 0}, {"quality": 0}],
)
def test_video_options_are_validated_by_the_storage(opts):
    with pytest.raises((ValueError, TypeError)):
        VideoPrep.build(**opts)


def test_video_prep_hands_its_options_to_a_video_storage():
    storage = VideoPrep.build(fps=5.0, short_edge=64, keyint=8).storage()
    assert (storage.fps, storage.short_edge, storage.keyint) == (5.0, 64, 8)


def test_video_prep_encodes_a_clip(tmp_path):
    pytest.importorskip("numba")
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    from stable_datasets.storage._video_build import video_decoder

    try:
        video_decoder()
    except ImportError:
        pytest.skip("needs torchcodec or decord")
    import subprocess

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=96x64:rate=8:duration=1", "-y", str(clip)],
        check=True,
    )
    out = VideoPrep.prepare(clip, short_edge=32, fps=4.0)
    assert isinstance(out, bytes | bytearray) and len(out) > 100


def test_base_prep_is_abstract_but_describable():
    with pytest.raises(NotImplementedError):
        Prep()(1)
