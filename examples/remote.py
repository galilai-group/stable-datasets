"""Open remote or local byte sources with open_source (install stable-datasets[remote] for s3/gs/az)."""

from stable_datasets.storage.sources import open_source


def main() -> None:
    local = open_source(["/etc/hosts"])
    buf, starts = local.read_ranges([0], [0], [64])
    print("read", len(buf), "bytes from /etc/hosts at", starts)


if __name__ == "__main__":
    main()
