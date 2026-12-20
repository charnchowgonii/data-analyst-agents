"""Create a sample e-commerce SQLite database (synthetic, reproducible data).

Run:  python create_db.py
"""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "sample.db"

REGIONS = ["North", "South", "East", "West"]
CITIES = {
    "North": ["Delhi", "Chandigarh", "Lucknow"],
    "South": ["Hyderabad", "Bengaluru", "Chennai"],
    "East": ["Kolkata", "Bhubaneswar", "Patna"],
    "West": ["Mumbai", "Pune", "Ahmedabad"],
}
SEGMENTS = ["Consumer", "Corporate", "Small Business"]
PRODUCTS = [
    # name, category, price, cost
    ("Wireless Mouse", "Electronics", 799, 420),
    ("Mechanical Keyboard", "Electronics", 3499, 2100),
    ("27-inch Monitor", "Electronics", 14999, 10500),
    ("USB-C Hub", "Electronics", 1999, 950),
    ("Noise-Cancelling Headphones", "Electronics", 8999, 5600),
    ("Office Chair", "Furniture", 7499, 4300),
    ("Standing Desk", "Furniture", 18999, 12100),
    ("Bookshelf", "Furniture", 4599, 2700),
    ("Desk Lamp", "Furniture", 1299, 640),
    ("Notebook Pack", "Stationery", 349, 120),
    ("Gel Pens (10)", "Stationery", 199, 70),
    ("Planner 2026", "Stationery", 599, 230),
    ("Whiteboard", "Stationery", 2499, 1300),
    ("Water Bottle", "Lifestyle", 699, 260),
    ("Backpack", "Lifestyle", 2299, 1150),
    ("Coffee Mug", "Lifestyle", 399, 140),
]
STATUSES = ["delivered"] * 85 + ["returned"] * 7 + ["cancelled"] * 8


def build(db_path: Path = DB_PATH, seed: int = 42) -> Path:
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            region TEXT NOT NULL,          -- North / South / East / West
            segment TEXT NOT NULL,         -- Consumer / Corporate / Small Business
            signup_date TEXT NOT NULL      -- YYYY-MM-DD
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,        -- Electronics / Furniture / Stationery / Lifestyle
            unit_price REAL NOT NULL,      -- selling price in INR
            unit_cost REAL NOT NULL        -- cost price in INR
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
            order_date TEXT NOT NULL,      -- YYYY-MM-DD
            status TEXT NOT NULL           -- delivered / returned / cancelled
        );
        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL REFERENCES orders(order_id),
            product_id INTEGER NOT NULL REFERENCES products(product_id),
            quantity INTEGER NOT NULL,
            discount REAL NOT NULL         -- fraction, e.g. 0.10 = 10% off
        );
        """
    )

    cur.executemany(
        "INSERT INTO products VALUES (?, ?, ?, ?, ?)",
        [(i + 1, *p) for i, p in enumerate(PRODUCTS)],
    )

    first = ["Aarav", "Diya", "Kabir", "Ananya", "Rohan", "Isha", "Vikram", "Meera",
             "Arjun", "Saanvi", "Karan", "Priya", "Aditya", "Neha", "Rahul", "Sneha"]
    last = ["Sharma", "Reddy", "Iyer", "Patel", "Das", "Khan", "Gupta", "Nair",
            "Singh", "Rao", "Mehta", "Bose"]
    customers = []
    start = date(2024, 1, 1)
    for cid in range(1, 401):
        region = rng.choice(REGIONS)
        customers.append((
            cid,
            f"{rng.choice(first)} {rng.choice(last)}",
            rng.choice(CITIES[region]),
            region,
            rng.choices(SEGMENTS, weights=[6, 3, 2])[0],
            (start + timedelta(days=rng.randint(0, 540))).isoformat(),
        ))
    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)", customers)

    order_id = 0
    item_id = 0
    orders, items = [], []
    for day in range(731):  # 2024-01-01 .. 2025-12-31
        d = start + timedelta(days=day)
        # Seasonality: busier in Oct-Dec (festive season) and slight growth over time.
        base = 3 + day / 365
        if d.month in (10, 11):
            base *= 1.8
        elif d.month == 12:
            base *= 1.4
        for _ in range(rng.randint(int(base * 0.6), int(base * 1.4) + 1)):
            cust = rng.choice(customers)
            if cust[5] > d.isoformat():
                continue  # customer had not signed up yet
            order_id += 1
            orders.append((order_id, cust[0], d.isoformat(), rng.choice(STATUSES)))
            for _ in range(rng.randint(1, 4)):
                item_id += 1
                pid = rng.choices(range(1, len(PRODUCTS) + 1),
                                  weights=[8, 4, 2, 5, 3, 3, 1, 2, 5, 9, 9, 6, 2, 7, 4, 8])[0]
                items.append((item_id, order_id, pid, rng.randint(1, 3),
                              rng.choice([0, 0, 0, 0.05, 0.10, 0.15, 0.20])))

    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    cur.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    con.commit()
    con.close()
    return db_path


if __name__ == "__main__":
    path = build()
    con = sqlite3.connect(path)
    for t in ["customers", "products", "orders", "order_items"]:
        print(f"{t}: {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]} rows")
    print(f"Created {path}")
