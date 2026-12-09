"""Split the Simple English Wikipedia snapshot and encode a lossless training pass."""

import argparse
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.tokenizer import get_tokenizer, get_tokenizer_sha256, get_token_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new corpus directory")
    args = parser.parse_args()
    tokenizer = get_tokenizer()
    if tokenizer.get_vocab_size() != 2048:
        parser.error("select the shared 2K tokenizer before exporting")
    output = args.output
    output.mkdir()
    parquet = output / "base_data_climbmix"
    parquet.mkdir()
    counts = dict(train_articles=0, validation_articles=0, train_bytes=0, train_tokens=0)
    token_bytes = get_token_bytes().numpy()
    schema = pa.schema([("text", pa.string())])
    with (pq.ParquetWriter(parquet / "train.parquet", schema) as train_writer,
          pq.ParquetWriter(parquet / "validation.parquet", schema) as val_writer,
          (output / "train.tokens.u16").open("wb") as stream):
        source = pq.ParquetFile(args.source)
        for batch in source.iter_batches(columns=["id", "text"], batch_size=1024):
            train, validation = [], []
            for article in batch.to_pylist():
                text = article["text"]
                if not text or not text.strip():
                    continue
                bucket = int.from_bytes(sha256(article["id"].encode()).digest()[:4], "big") % 100
                (validation if bucket == 0 else train).append(text)
            counts["train_articles"] += len(train)
            counts["validation_articles"] += len(validation)
            if validation:
                val_writer.write_table(pa.Table.from_pydict({"text": validation}, schema=schema))
            if train:
                train_writer.write_table(pa.Table.from_pydict({"text": train}, schema=schema))
                encoded = tokenizer.encode(train, prepend=tokenizer.get_bos_token_id(), num_threads=4)
                tokens = np.fromiter(chain.from_iterable(encoded), dtype="<u2")
                num_bytes = sum(len(text.encode()) for text in train)
                if int(token_bytes[tokens].sum()) != num_bytes:
                    raise ValueError("Tokenizer did not preserve all source text bytes")
                counts["train_bytes"] += num_bytes
                counts["train_tokens"] += len(tokens)
                tokens.tofile(stream)
    metadata = {**counts, "tokenizer_sha256": get_tokenizer_sha256(),
                "train_targets": counts["train_tokens"] - 1, "validation_split": "SHA256(article id) mod 100 = 0"}
    (output / "corpus.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
