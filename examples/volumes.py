"""VolumeStorage decode_loader on a builder that provides local volumes (KiTS23 needs local data)."""


def main() -> None:
    print(
        "KiTS23 with VolumeStorage requires a local kits23/dataset tree; see docs/source/datasets/kits23.rst.\n"
        "Example decode API:\n"
        "  loader = ds.decode_loader(2, sampler=Foreground(classes=[2], p=0.33), shuffle=True)\n"
        "  batch = next(iter(loader))"
    )


if __name__ == "__main__":
    main()
