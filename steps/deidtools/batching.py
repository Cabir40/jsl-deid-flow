"""
Simple batch helpers for one table.

    batches = make_batches(input_dir, output_dir, files_per_batch=10)   # config list
    for b in pending_batches(batches):                                  # only batches not done yet
        ...process b["files"], write to b["out"]...
    df = read_results(spark, output_dir)                                # all results, one read

Input files  : data_<a>_<b>_<c>.snappy.parquet  -> grouped by data_<a>_<b>
Output       : <output_dir>/<batch name>/        e.g. CE_STRING_RESULT.parquet/data_0_0_p00/
A batch is done when its output folder has Spark's _SUCCESS file.
"""

import os
import re

FILE_RE = re.compile(r"^(data_\d+_\d+)_(\d+)\..*parquet$")


def _num_key(text):
    return [int(n) for n in re.findall(r"\d+", text)]       # data_0_10 after data_0_9


def make_batches(input_dir, output_dir, files_per_batch=None):
    """Return the batch config list: [{"name", "files", "out"}, ...] in file order.

    Files are grouped by data_<a>_<b>. files_per_batch splits each group into smaller batches
    (e.g. 10 -> a 40-file group gives 4 batches). None = one batch per group.
    """
    groups = {}
    for f in os.listdir(input_dir):
        m = FILE_RE.match(f)
        if m:
            groups.setdefault(m.group(1), []).append(f)

    batches = []
    for group in sorted(groups, key=_num_key):
        files = sorted(groups[group], key=_num_key)
        size = files_per_batch or len(files)
        for i in range(0, len(files), size):
            name = f"{group}_p{i // size:02d}"
            batches.append({
                "name": name,
                "files": [os.path.join(input_dir, f) for f in files[i:i + size]],
                "out": os.path.join(output_dir, name),
            })
    return batches


def is_done(batch):
    return os.path.exists(os.path.join(batch["out"], "_SUCCESS"))


def pending_batches(batches):
    """Batches whose output is missing or incomplete. Prints a short status."""
    todo = [b for b in batches if not is_done(b)]
    print(f"{len(batches) - len(todo)}/{len(batches)} batches done, {len(todo)} to run")
    return todo


def read_results(spark, output_dir):
    """Read all finished batch outputs of a table in one call."""
    dirs = sorted((os.path.join(output_dir, d) for d in os.listdir(output_dir)
                   if os.path.exists(os.path.join(output_dir, d, "_SUCCESS"))), key=_num_key)
    if not dirs:
        raise FileNotFoundError(f"no finished batches in {output_dir}")
    print(f"reading {len(dirs)} batches")
    return spark.read.parquet(*dirs)
