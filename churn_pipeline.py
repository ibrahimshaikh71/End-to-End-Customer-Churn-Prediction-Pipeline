"""
End-to-End Customer Churn Prediction Pipeline

Question answered: will a customer stop placing COMPLETED orders in the 90
days after a snapshot date?

  E  extract  : customers.csv + nested orders.json + SQLite (sessions, tickets)
  T  transform: flatten JSON, SQL aggregation, behavioural features
  L  load     : feature table saved to SQLite (warehouse.db)
  ML          : Scikit-learn Pipeline (impute -> log/scale -> one-hot -> logistic regression)

Target-leakage prevention
  * every feature uses only rows dated <= snapshot_date
  * the label uses only completed orders in (snapshot_date, snapshot_date + 90 days]
  * only customers who were active before the snapshot (a completed order in the
    previous 180 days) are scored, so already-lost customers don't inflate the score
  * out-of-time validation: train on an earlier snapshot, test on a later one
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA = Path("data")
HORIZON_DAYS = 90
ACTIVE_WINDOW_DAYS = 180
RANDOM_STATE = 42


# --------------------------------------------------------------------------- #
# EXTRACT
# --------------------------------------------------------------------------- #
def extract_customers():
    return pd.read_csv(DATA / "customers.csv", parse_dates=["signup_date"])


def extract_orders():
    """Flatten nested JSON (customer -> orders -> items) to one row per order."""
    with open(DATA / "orders.json") as f:
        raw = json.load(f)
    orders = pd.json_normalize(
        raw, record_path="orders", meta=["customer_id"], sep="_"
    )
    # order value from the nested items list
    orders["n_items"] = orders["items"].apply(lambda it: sum(i["qty"] for i in it))
    orders["order_value"] = orders["items"].apply(
        lambda it: sum(i["qty"] * i["unit_price"] for i in it)
    ) + orders["shipping_fee"]
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    return orders.drop(columns=["items"])


def sql_behavior_features(snapshot):
    """Session and ticket aggregates computed in SQL, filtered to <= snapshot."""
    con = sqlite3.connect(DATA / "behavior.db")
    q = """
    SELECT c.customer_id,
        COALESCE(s.sessions_30, 0)  AS sessions_30,
        COALESCE(s.sessions_90, 0)  AS sessions_90,
        COALESCE(s.pages_90, 0)     AS pages_90,
        COALESCE(t.tickets_total, 0) AS tickets_total,
        COALESCE(t.tickets_90, 0)    AS tickets_90
    FROM (SELECT DISTINCT customer_id FROM sessions
          UNION SELECT DISTINCT customer_id FROM support_tickets) c
    LEFT JOIN (
        SELECT customer_id,
            SUM(session_date > date(:snap, '-30 day')) AS sessions_30,
            SUM(session_date > date(:snap, '-90 day')) AS sessions_90,
            SUM(CASE WHEN session_date > date(:snap, '-90 day') THEN pages_viewed ELSE 0 END) AS pages_90
        FROM sessions WHERE session_date <= :snap GROUP BY customer_id
    ) s ON s.customer_id = c.customer_id
    LEFT JOIN (
        SELECT customer_id,
            COUNT(*) AS tickets_total,
            SUM(ticket_date > date(:snap, '-90 day')) AS tickets_90
        FROM support_tickets WHERE ticket_date <= :snap GROUP BY customer_id
    ) t ON t.customer_id = c.customer_id
    """
    df = pd.read_sql_query(q, con, params={"snap": snapshot.strftime("%Y-%m-%d")})
    con.close()
    return df


# --------------------------------------------------------------------------- #
# TRANSFORM
# --------------------------------------------------------------------------- #
def build_dataset(snapshot, customers, orders):
    snapshot = pd.Timestamp(snapshot)
    horizon_end = snapshot + pd.Timedelta(days=HORIZON_DAYS)

    past = orders[orders["order_date"] <= snapshot]                    # features only
    future = orders[(orders["order_date"] > snapshot) &
                    (orders["order_date"] <= horizon_end)]             # label only

    comp = past[past["status"] == "completed"].copy()
    comp["age_days"] = (snapshot - comp["order_date"]).dt.days

    g = comp.groupby("customer_id")
    f = pd.DataFrame({
        "recency_days": g["age_days"].min(),
        "orders_total": g.size(),
        "orders_30": g["age_days"].apply(lambda s: (s <= 30).sum()),
        "orders_90": g["age_days"].apply(lambda s: (s <= 90).sum()),
        "orders_180": g["age_days"].apply(lambda s: (s <= 180).sum()),
        "revenue_total": g["order_value"].sum(),
        "revenue_90": comp[comp.age_days <= 90].groupby("customer_id")["order_value"].sum(),
        "avg_order_value": g["order_value"].mean(),
        "avg_items": g["n_items"].mean(),
        "avg_gap_days": g["order_date"].apply(
            lambda s: s.sort_values().diff().dt.days.mean() if len(s) > 1 else np.nan),
    })
    f["revenue_90"] = f["revenue_90"].fillna(0)
    # trend: last 90 days vs the 90 days before that
    prev_90 = f["orders_180"] - f["orders_90"]
    f["order_trend"] = (f["orders_90"] + 1) / (prev_90 + 1)
    # recency relative to the customer's own rhythm
    f["recency_vs_gap"] = (f["recency_days"] / f["avg_gap_days"]).replace([np.inf, -np.inf], np.nan)

    # cancellation / return behaviour (all statuses)
    allp = past.assign(
        cancelled=(past.status == "cancelled").astype(int),
        returned=(past.status == "returned").astype(int),
        recent=((snapshot - past.order_date).dt.days <= 90).astype(int),
    )
    ga = allp.groupby("customer_id")
    f["cancel_rate"] = ga["cancelled"].mean()
    f["return_rate"] = ga["returned"].mean()
    f["cancel_rate_90"] = (allp[allp.recent == 1].groupby("customer_id")["cancelled"].mean())
    f["express_share"] = ga["shipping_method"].apply(lambda s: (s == "express").mean())

    # SQL behavioural features
    f = f.join(sql_behavior_features(snapshot).set_index("customer_id"), how="left")
    for c in ["sessions_30", "sessions_90", "pages_90", "tickets_total", "tickets_90"]:
        f[c] = f[c].fillna(0)

    # customer profile
    cust = customers[customers.signup_date <= snapshot].set_index("customer_id").copy()
    cust["tenure_days"] = (snapshot - cust["signup_date"]).dt.days
    cust = cust.drop(columns=["signup_date"])
    df = cust.join(f, how="inner")

    # population: customers who were active before the snapshot
    df = df[df["recency_days"] <= ACTIVE_WINDOW_DAYS]

    # label: no completed order in the next 90 days
    retained = set(future.loc[future.status == "completed", "customer_id"])
    df["churned"] = (~df.index.isin(retained)).astype(int)
    df["snapshot_date"] = snapshot
    return df


# --------------------------------------------------------------------------- #
# LOAD
# --------------------------------------------------------------------------- #
def load_features(df, name):
    con = sqlite3.connect("warehouse.db")
    df.reset_index().assign(snapshot_date=lambda d: d.snapshot_date.astype(str)) \
        .to_sql(name, con, if_exists="replace", index=False)
    con.close()


# --------------------------------------------------------------------------- #
# MODEL
# --------------------------------------------------------------------------- #
LOG_COLS = ["orders_total", "orders_30", "orders_90", "orders_180", "revenue_total",
            "revenue_90", "avg_order_value", "avg_items", "avg_gap_days", "recency_days",
            "order_trend", "recency_vs_gap", "sessions_30", "sessions_90", "pages_90",
            "tickets_total", "tickets_90", "tenure_days"]
PLAIN_COLS = ["age", "cancel_rate", "return_rate", "cancel_rate_90", "express_share",
              "loyalty_member"]
CAT_COLS = ["country", "acquisition_channel"]
FEATURES = LOG_COLS + PLAIN_COLS + CAT_COLS


def _log1p(x):
    return np.log1p(np.clip(x, 0, None))


def make_pipeline():
    log_branch = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    plain_branch = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_branch = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("log", log_branch, LOG_COLS),
        ("plain", plain_branch, PLAIN_COLS),
        ("cat", cat_branch, CAT_COLS),
    ])
    return Pipeline([
        ("prep", pre),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


def main():
    customers, orders = extract_customers(), extract_orders()
    print(f"Extracted: {len(customers)} customers, {len(orders)} orders")

    # main snapshot (labels run to the end of the data) + an earlier one
    df_main = build_dataset("2026-04-01", customers, orders)
    df_early = build_dataset("2026-01-01", customers, orders)
    load_features(df_main, "features_2026_04_01")
    load_features(df_early, "features_2026_01_01")
    print(f"Snapshot 2026-04-01: {len(df_main)} active customers, "
          f"churn rate {df_main.churned.mean():.1%}")

    X, y = df_main[FEATURES], df_main["churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)

    # tune regularisation with cross-validation on the training part only
    search = GridSearchCV(
        make_pipeline(), {"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]},
        scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))
    search.fit(X_tr, y_tr)
    model = search.best_estimator_
    proba = model.predict_proba(X_te)[:, 1]
    auc_holdout = roc_auc_score(y_te, proba)

    # out-of-time: fit on the earlier snapshot, score the later one
    oot_model = make_pipeline().set_params(clf__C=search.best_params_["clf__C"])
    oot_model.fit(df_early[FEATURES], df_early["churned"])
    auc_oot = roc_auc_score(df_main["churned"], oot_model.predict_proba(df_main[FEATURES])[:, 1])

    print("\n=== RESULTS ===")
    print(f"Best C                      : {search.best_params_['clf__C']}")
    print(f"5-fold CV ROC-AUC (train)   : {search.best_score_:.4f}")
    print(f"Hold-out ROC-AUC (25% test) : {auc_holdout:.4f}")
    print(f"Out-of-time ROC-AUC         : {auc_oot:.4f}  (train 2026-01-01 -> test 2026-04-01)")
    pred = (proba >= 0.5).astype(int)
    print("\nConfusion matrix (threshold 0.5):\n", confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, target_names=["retained", "churned"], digits=3))

    # which features drive churn
    names = model.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values()
    print("Strongest drivers (standardised coefficients)")
    print("  lower churn :", ", ".join(f"{n.split('__')[1]} ({v:+.2f})" for n, v in coef.head(4).items()))
    print("  higher churn:", ", ".join(f"{n.split('__')[1]} ({v:+.2f})" for n, v in coef.tail(4)[::-1].items()))

    RocCurveDisplay.from_predictions(y_te, proba, name=f"Logistic regression (AUC {auc_holdout:.3f})")
    import matplotlib.pyplot as plt
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.title("Churn model - ROC curve (hold-out set)")
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)

    import joblib
    joblib.dump(model, "churn_model.joblib")
    return auc_holdout, auc_oot


if __name__ == "__main__":
    main()
