"""Tar and Parquet shard *bytes* live under stable_datasets.storage; shard streams with transforms are in stable-pretraining."""


def main() -> None:
    print(
        "Public helpers: ShardResolver, open_tar, iter_tar_samples, parquet_shards (see sds-contract).\n"
        "Iterable shard training: https://github.com/sami-bg/stable-SSL stream_shards"
    )


if __name__ == "__main__":
    main()
