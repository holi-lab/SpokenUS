#!/usr/bin/env python3
"""
Split a training parquet file into shards and write the list of shards.

    python tools/shard_parquet.py --input train.parquet --output_dir shards \
        --num_shards 40 --data_list $SPOKENUS_DATA_DIR/train.data.list

Stage 2 training reads the data list: one parquet path per line. With several
GPUs each process takes its own share of the shards.
"""
import argparse
import os

import pyarrow as pa
import pyarrow.parquet as pq


def shard_parquet(src: str, out_dir: str, num_shards: int, list_path: str, batch_size: int = 1024) -> list:
    """Write `src` as `num_shards` files whose sizes differ by at most one row,
    in row order, and their absolute paths to `list_path`. Returns the paths.
    With fewer rows than shards, each row gets its own file. Shards are named
    after the list: train.data.list gets train_000.parquet, ...; valid.data.list
    gets valid_000.parquet, ..."""
    name = os.path.basename(list_path).split(".")[0]
    os.makedirs(out_dir, exist_ok=True)
    source = pq.ParquetFile(src)
    rows = source.metadata.num_rows
    schema = source.schema_arrow
    num_shards = max(1, min(num_shards, rows))
    base, extra = divmod(rows, num_shards)
    sizes = [base + 1 if index < extra else base for index in range(num_shards)]

    out_paths = []
    writer = None
    room = 0          # rows the current shard can still take
    for batch in source.iter_batches(batch_size=batch_size):
        table = pa.Table.from_batches([batch], schema=schema)
        offset = 0
        while offset < table.num_rows:
            if room == 0:
                if writer is not None:
                    writer.close()
                out_path = os.path.join(out_dir, f"{name}_{len(out_paths):03d}.parquet")
                writer = pq.ParquetWriter(out_path, schema)
                room = sizes[len(out_paths)]
                out_paths.append(os.path.abspath(out_path))
            take = min(room, table.num_rows - offset)
            writer.write_table(table.slice(offset, take))
            offset += take
            room -= take
    if writer is not None:
        writer.close()

    with open(list_path, "w", encoding="utf-8") as f:
        for path in out_paths:
            f.write(path + "\n")
    return out_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--input", required=True, help="parquet file from prepare_tod_parquet.py")
    parser.add_argument("--output_dir", required=True, help="folder for the shards")
    parser.add_argument("--num_shards", type=int, default=40)
    parser.add_argument("--data_list", required=True, help="file to write the shard paths to")
    args = parser.parse_args()

    paths = shard_parquet(args.input, args.output_dir, args.num_shards, args.data_list)
    print(f"shards={len(paths)}, data_list={args.data_list}")


if __name__ == "__main__":
    main()
