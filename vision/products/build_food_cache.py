"""Build the offline Open Food Facts lookup used by 'b' for food and grocery barcodes.

Usage (from the repo root; the download is ~0.9 GB and takes a while):
    python -m vision.products.build_food_cache                          # download and build
    python -m vision.products.build_food_cache --file products.csv.gz   # use a downloaded export
    python -m vision.products.build_food_cache --country en:united-states,en:canada   # smaller
    python -m vision.products.build_food_cache --source beauty      # Open Beauty Facts (cosmetics)
    python -m vision.products.build_food_cache --source products    # Open Products Facts (everything else)

Source: the nightly CSV export (tab-separated, UTF-8, gzip), see
https://world.openfoodfacts.org/data. Only the columns the app speaks are kept: code,
product_name (else generic_name), brands, quantity. Rows without a usable barcode
(vision.products.food_catalog.food_key) or without a name are skipped. --country keeps
products whose countries_tags contain one of the given tags.

Writes vision/products/data/off_products_<YYYY-MM-DD>.sqlite (gitignored), dated by the
build day (the export has no single date). Open Food Facts data is under the Open
Database License: keep the attribution in meta and don't commit the file.
"""
import argparse
import csv
import gzip
import io
import os
import sqlite3
import sys
import time
import urllib.request

from vision.products.food_catalog import DATA_DIR, food_key

EXPORT_URL = "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"
ATTRIBUTION = "Open Food Facts (https://world.openfoodfacts.org), Open Database License (ODbL)"
# --source: the Open Food Facts family shares one export format (https://world.openfoodfacts.org/data)
SOURCES = {
    "food": (EXPORT_URL, ATTRIBUTION),
    "beauty": ("https://static.openbeautyfacts.org/data/en.openbeautyfacts.org.products.csv.gz",
               "Open Beauty Facts (https://world.openbeautyfacts.org), Open Database License (ODbL)"),
    "products": ("https://static.openproductsfacts.org/data/en.openproductsfacts.org.products.csv.gz",
                 "Open Products Facts (https://world.openproductsfacts.org), Open Database License (ODbL)"),
}
MAX_TEXT = 200          # longer names/brands are cut: they are spoken, not stored for analysis
BATCH = 10000


def _text(value):
    value = " ".join((value or "").split())
    return value[:MAX_TEXT] or None


def rows(lines, countries=None):
    """(key, code, name, brands, quantity) for each usable row of a TSV export.

    Reads by column position (the export has ~200 columns; a dict per row would be slow)."""
    csv.field_size_limit(sys.maxsize)
    reader = csv.reader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(reader, [])
    missing = {"code", "product_name", "brands", "quantity"} - set(header)
    if missing:
        raise ValueError(f"not an Open Food Facts CSV export: missing columns {sorted(missing)}")
    col = {name: header.index(name) for name in ("code", "product_name", "generic_name", "brands", "quantity",
                                                 "countries_tags") if name in header}
    width = max(col.values()) + 1
    get = lambda row, name: row[col[name]] if name in col and len(row) > col[name] else ""
    for row in reader:
        if len(row) < width and len(row) <= col["code"]:
            continue
        key = food_key(get(row, "code"))
        if key is None:
            continue
        name = _text(get(row, "product_name")) or _text(get(row, "generic_name"))
        if name is None:
            continue
        if countries and not countries & set(get(row, "countries_tags").split(",")):
            continue
        yield key, get(row, "code").strip(), name, _text(get(row, "brands")), _text(get(row, "quantity"))


def build(lines, path, countries=None, source=EXPORT_URL, progress=None, attribution=ATTRIBUTION):
    """Write the SQLite lookup to path (replacing it); returns the number of products."""
    tmp = path + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    db = sqlite3.connect(tmp)
    db.executescript("""
        PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF;
        CREATE TABLE products (key TEXT PRIMARY KEY, code TEXT, name TEXT, brands TEXT, quantity TEXT) WITHOUT ROWID;
        CREATE TABLE meta (name TEXT PRIMARY KEY, value TEXT);
    """)
    batch, seen = [], 0
    for seen, row in enumerate(rows(lines, countries), 1):
        batch.append(row)
        if len(batch) >= BATCH:
            db.executemany("INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?, ?)", batch)
            batch = []
            if progress:
                progress(seen)
    db.executemany("INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?, ?)", batch)
    count = db.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    db.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("source", source), ("built", time.strftime("%Y-%m-%d %H:%M:%S")), ("products", str(count)),
        ("countries", ",".join(sorted(countries)) if countries else "all"), ("attribution", attribution)])
    db.commit()
    db.close()
    os.replace(tmp, path)
    return count


def open_export(file=None, url=EXPORT_URL):
    """Text lines of the (gzipped) export, streamed: the 9 GB file is never held in memory."""
    raw = open(file, "rb") if file else urllib.request.urlopen(url)
    if (file or url).endswith(".gz"):
        raw = gzip.GzipFile(fileobj=raw)
    return io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", help="an already downloaded export (.csv or .csv.gz)")
    parser.add_argument("--source", choices=sorted(SOURCES), default="food",
                        help="food (Open Food Facts), beauty (Open Beauty Facts) or products (Open Products Facts)")
    parser.add_argument("--url", help="the export to read (default: the --source's nightly export)")
    parser.add_argument("--country", help="comma-separated countries_tags to keep, e.g. en:united-states")
    parser.add_argument("--out-dir", default=DATA_DIR)
    args = parser.parse_args(argv)
    countries = {c.strip() for c in args.country.split(",") if c.strip()} if args.country else None
    os.makedirs(args.out_dir, exist_ok=True)
    from vision.products.food_catalog import DATABASES
    url, attribution = SOURCES[args.source]
    url = args.url or url
    path = os.path.join(args.out_dir, f"{DATABASES[args.source][0]}{time.strftime('%Y-%m-%d')}.sqlite")
    print(f"Reading {args.file or url} ...")
    start = time.time()
    count = build(open_export(args.file, url), path, countries, source=args.file or url,
                  progress=lambda n: print(f"  {n:,} products", end="\r", flush=True), attribution=attribution)
    print(f"\nWrote {count:,} products to {path} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
