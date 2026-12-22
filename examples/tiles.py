"""TileStorage on synthetic CAMELYON16 fixtures (see stable_datasets/tests/images/test_camelyon16.py)."""


def main() -> None:
    print(
        "Run stable_datasets/tests/images/test_camelyon16.py for a full tile pipeline.\n"
        "Training API:\n"
        "  ds = CAMELYON16(..., storage=TileStorage(tile=512, ...))\n"
        "  loader = ds.decode_loader(64, mpp=0.5, shuffle=True)"
    )


if __name__ == "__main__":
    main()
