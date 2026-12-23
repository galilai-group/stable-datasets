"""Video store and decode_loader clips (synthetic-friendly)."""

from stable_datasets import VideoStorage
from stable_datasets.loading import ClipWindows
from stable_datasets.video import CLEVRER


def main() -> None:
    ds = CLEVRER(split="train", storage=VideoStorage(codec="jpeg", fps=8, short_edge_px=96))
    loader = ds.decode_loader(2, frames=8, shuffle=False, device="cpu")
    batch = next(iter(loader))
    print("clip batch keys:", batch.keys())
    print("frames shape:", batch.get("video", batch.get("image")).shape)

    windows = ClipWindows(8, stride=2, mode="strided")
    strided = ds.decode_loader(2, windows=windows, shuffle=False)
    print("strided batch:", next(iter(strided))["sample_idx"])


if __name__ == "__main__":
    main()
