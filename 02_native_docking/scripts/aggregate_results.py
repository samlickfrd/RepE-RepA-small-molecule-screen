"""Aggregate result JSONs without passing a library-sized shell argument list."""
import csv
import json
import sys
from pathlib import Path


def aggregate(result_files, output_csv):
    rows = []
    for path in result_files:
        with open(path) as handle:
            rows.append(json.load(handle))
    fields = sorted({key for row in rows for key in row}) or ['id', 'affinity', 'status']
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    aggregate(sys.argv[1:-1], sys.argv[-1])
