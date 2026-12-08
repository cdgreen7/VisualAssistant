"""Offline Open Food Facts lookup: barcode -> product name, brand and quantity.

Used by 'b' only when the FDA data has no record for a barcode (status UNRESOLVED), so a
food or grocery item can still be named ("Honey Nut Cheerios, General Mills"). It never
takes part in medicine identification: no ProductMatcher, no reconcile(), no VERIFIED.

Open Food Facts is crowd-sourced: names and brands are entered by volunteers and are not
checked like FDA listings. The app says where a name came from ("Food database: ...").

The data is a SQLite file built once by vision/products/build_food_cache.py from the
nightly Open Food Facts export, so main.py needs no network:

    vision/products/data/off_products_<YYYY-MM-DD>.sqlite      (gitignored)
    table products(key TEXT PRIMARY KEY, code, name, brands, quantity) WITHOUT ROWID
    table meta(name TEXT PRIMARY KEY, value)

key is the barcode as 13 digits (UPC-A / EAN-13 with a valid check digit, see
vision.products.ndc.normalize_upc); UPC-A 305730150200 and EAN-13 0305730150200 share a key.
FoodCatalog.find() opens the newest such file in the data directory (no hard-coded date).
"""
import glob
import os
import sqlite3

from vision.products.ndc import normalize_upc

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PATTERN = "off_products_*.sqlite"
# The Open Food Facts family: same export format, different products. Looked up in this order
# (vision/products/build_food_cache.py --source builds each). kind -> (file prefix, spoken name)
DATABASES = {
    "food": ("off_products_", "Food database"),             # Open Food Facts
    "beauty": ("obf_products_", "Beauty database"),          # Open Beauty Facts: cosmetics, toiletries
    "products": ("opf_products_", "Product database"),       # Open Products Facts: everything else
}


def food_key(value):
    """13-digit lookup key for a UPC-A / EAN-13 value, or None.

    In-store and restricted-circulation numbers (GS1 prefixes 20-29: weighed items, store
    codes, and Open Food Facts' own numbers for products without a barcode) mean different
    things in different shops, so they get no key."""
    key = normalize_upc(value)
    if key is None or key[0] == "2" or key[:2] == "02":
        return None
    return key


class FoodCatalog:
    def __init__(self, path, kind="food"):
        self.path, self.kind = path, kind
        # read-only; check_same_thread=False so the background OCR thread could use it too
        self._db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self.meta = dict(self._db.execute("SELECT name, value FROM meta"))

    @classmethod
    def find(cls, directory=DATA_DIR, kind="food"):
        """The newest <prefix>*.sqlite of this kind in directory, opened; None if there is none."""
        paths = sorted(glob.glob(os.path.join(directory, DATABASES[kind][0] + "*.sqlite")))
        return cls(paths[-1], kind) if paths else None

    @classmethod
    def find_all(cls, directory=DATA_DIR):
        """Every database kind that has been built, as one ProductDatabases; None if none has."""
        found = [db for db in (cls.find(directory, kind) for kind in DATABASES) if db is not None]
        return ProductDatabases(found) if found else None

    def __len__(self):
        return int(self.meta.get("products", 0))

    def lookup(self, value):
        """{"code", "name", "brands", "quantity"} for a barcode value, or None."""
        key = food_key(value)
        if key is None:
            return None
        row = self._db.execute("SELECT code, name, brands, quantity FROM products WHERE key = ?", (key,)).fetchone()
        return dict(zip(("code", "name", "brands", "quantity"), row), database=self.kind) if row else None

    def close(self):
        self._db.close()


class ProductDatabases:
    """Several FoodCatalogs looked up in DATABASES order: the first one that knows a barcode wins."""
    def __init__(self, catalogs):
        self.catalogs = list(catalogs)

    def __len__(self):
        return sum(len(c) for c in self.catalogs)

    @property
    def path(self):
        return ", ".join(f"{c.kind}: {os.path.basename(c.path)} ({len(c):,})" for c in self.catalogs)

    def lookup(self, value):
        for catalog in self.catalogs:
            found = catalog.lookup(value)
            if found:
                return found
        return None

    def close(self):
        for catalog in self.catalogs:
            catalog.close()


def database_name(product):
    """'Food database', 'Beauty database' or 'Product database' for a lookup result."""
    return DATABASES.get(product.get("database") or "food", DATABASES["food"])[1]


def describe_food(food):
    """'Honey Nut Cheerios - General Mills - 10.8 oz' (the parts that are known)."""
    return " - ".join(part for part in (food.get("name"), food.get("brands"), food.get("quantity")) if part)
