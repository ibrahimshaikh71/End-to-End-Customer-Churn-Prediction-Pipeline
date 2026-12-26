"""
Step 1 - Generate synthetic online-store data in three different source formats.

  data/customers.csv      -> customer profile table (flat)
  data/orders.json        -> orders per customer, nested (orders -> items, shipping)
  data/behavior.db        -> SQLite: web sessions + support tickets

Each customer has a hidden "satisfaction" score and a hidden lifetime. Their
ordering slows down before they leave, and after they leave they never order
again. The model never sees these hidden values, it only sees behaviour.
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 8000
DATA_START = pd.Timestamp("2024-01-01")
DATA_END = pd.Timestamp("2026-06-30")          # last day of data
LAST_SIGNUP = pd.Timestamp("2026-03-01")
FADE_DAYS = 75                                  # engagement fades before leaving

COUNTRIES = ["India", "UAE", "UK", "USA", "Germany"]
CHANNELS = ["organic", "paid_search", "social", "referral", "email"]
SHIP_METHODS = ["standard", "express", "pickup"]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def thinned_times(rng, rate_per_day, start, end, churn_day, fade_days=FADE_DAYS):
    """Event days (as day offsets) from a Poisson process whose rate fades to
    15% in the last `fade_days` before churn and is zero afterwards."""
    dur = max((end - start).days, 1)
    n = rng.poisson(rate_per_day * dur)
    t = rng.uniform(0, dur, n)
    days_to_churn = churn_day - t
    fade = np.clip(days_to_churn / fade_days, 0.15, 1.0)
    keep = rng.uniform(size=n) < fade
    return np.sort(t[keep])


def generate(out_dir="data"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    max_signup_offset = (LAST_SIGNUP - DATA_START).days
    customers, orders_json, sessions, tickets = [], [], [], []
    order_id = 100000
    ticket_id = 1

    for cid in range(1, N_CUSTOMERS + 1):
        signup = DATA_START + pd.Timedelta(days=int(rng.integers(0, max_signup_offset)))
        satisfaction = rng.normal()
        loyalty = int(rng.random() < 0.3)
        age = int(np.clip(rng.normal(34, 10), 18, 70))
        country = rng.choice(COUNTRIES, p=[0.35, 0.15, 0.15, 0.25, 0.10])
        channel = rng.choice(CHANNELS, p=[0.3, 0.25, 0.2, 0.15, 0.1])

        # hidden lifetime: unhappier customers leave sooner
        lifetime = rng.exponential(330 * np.exp(0.45 * satisfaction + 0.25 * loyalty))
        churn_date = signup + pd.Timedelta(days=lifetime)
        active_end = min(churn_date, DATA_END)
        churn_day = lifetime  # offset in days from signup

        order_rate = np.exp(rng.normal(np.log(1 / 40), 0.55))   # orders per day

        # a guaranteed first order right after signup
        offsets = [float(rng.integers(0, 5))]
        offsets += list(thinned_times(rng, order_rate, signup, active_end, churn_day))
        cancel_p = sigmoid(-2.3 - 0.7 * satisfaction)

        order_list = []
        for off in offsets:
            odate = signup + pd.Timedelta(days=off)
            if odate > DATA_END:
                continue
            u = rng.random()
            status = "cancelled" if u < cancel_p else ("returned" if u < cancel_p + 0.05 else "completed")
            n_items = int(rng.integers(1, 5))
            items = [
                {
                    "sku": f"SKU{int(rng.integers(1, 400)):04d}",
                    "qty": int(rng.integers(1, 3)),
                    "unit_price": round(float(rng.lognormal(np.log(25), 0.6)), 2),
                }
                for _ in range(n_items)
            ]
            order_list.append(
                {
                    "order_id": order_id,
                    "order_date": odate.strftime("%Y-%m-%d"),
                    "status": status,
                    "items": items,
                    "shipping": {
                        "method": str(rng.choice(SHIP_METHODS, p=[0.6, 0.3, 0.1])),
                        "fee": round(float(rng.choice([0, 3.99, 7.99], p=[0.4, 0.4, 0.2])), 2),
                    },
                }
            )
            order_id += 1
        orders_json.append({"customer_id": cid, "orders": order_list})

        # web sessions (about 6x as frequent as orders, same fade)
        for off in thinned_times(rng, order_rate * 6, signup, active_end, churn_day):
            sessions.append(
                (cid, (signup + pd.Timedelta(days=off)).strftime("%Y-%m-%d"),
                 int(rng.integers(1, 30)))
            )

        # support tickets: unhappier customers raise more
        t_rate = 0.004 * np.exp(-0.7 * satisfaction)
        n_t = rng.poisson(t_rate * max((active_end - signup).days, 1))
        for off in np.sort(rng.uniform(0, max((active_end - signup).days, 1), n_t)):
            tickets.append(
                (ticket_id, cid, (signup + pd.Timedelta(days=off)).strftime("%Y-%m-%d"),
                 str(rng.choice(["delivery", "refund", "product", "payment"])))
            )
            ticket_id += 1

        customers.append(
            dict(customer_id=cid, signup_date=signup.strftime("%Y-%m-%d"), age=age,
                 country=country, acquisition_channel=channel, loyalty_member=loyalty)
        )

    cust_df = pd.DataFrame(customers)
    # realistic mess: a few missing ages / channels for the imputers to handle
    cust_df.loc[cust_df.sample(frac=0.03, random_state=1).index, "age"] = np.nan
    cust_df.loc[cust_df.sample(frac=0.02, random_state=2).index, "acquisition_channel"] = np.nan
    cust_df.to_csv(out / "customers.csv", index=False)

    with open(out / "orders.json", "w") as f:
        json.dump(orders_json, f)

    db_path = out / "behavior.db"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE sessions (customer_id INT, session_date TEXT, pages_viewed INT);
        CREATE TABLE support_tickets (ticket_id INT, customer_id INT, ticket_date TEXT, category TEXT);
        """
    )
    con.executemany("INSERT INTO sessions VALUES (?,?,?)", sessions)
    con.executemany("INSERT INTO support_tickets VALUES (?,?,?,?)", tickets)
    con.commit()
    con.close()

    n_orders = sum(len(c["orders"]) for c in orders_json)
    print(f"customers={len(cust_df)} orders={n_orders} sessions={len(sessions)} tickets={len(tickets)}")


if __name__ == "__main__":
    generate()
