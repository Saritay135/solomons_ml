"""Decision tree on the fake courier data (plaintext only).

Run:  python decision_tree.py
Needs: numpy, pandas, scikit-learn (Python 3.12, e.g. orion-env).
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "fake_deliveries.csv"
RESULTS = HERE / "results"
SEED = 0

# ---- Step 1: load the data ------------------------------------------------
df = pd.read_csv(DATA)
print("rows, columns:", df.shape)

# delivery_minutes = drive_minutes + dwell_minutes, so those two columns would
# hand the model the answer. delivery_id is only a label.
gap = (df["drive_minutes"] + df["dwell_minutes"] - df["delivery_minutes"]).abs().max()
print("largest gap between drive+dwell and delivery:", round(gap, 3))
df = df.drop(columns=["delivery_id", "drive_minutes", "dwell_minutes"])

# ---- Step 2: inputs and target -------------------------------------------
numeric = ["driver_experience_yrs", "distance_km", "weight_kg", "hour",
           "is_rush_hour", "is_holiday", "parcel_locker_used",
           "stops_on_route", "traffic_index"]
categorical = ["zone", "vehicle", "weather"]

X = df[numeric].copy()
X["distance_km"] = np.log1p(X["distance_km"])
X["weight_kg"] = np.log1p(X["weight_kg"])
X = pd.concat([X, pd.get_dummies(df[categorical]).astype(float)], axis=1)
print("number of inputs:", X.shape[1])

y = np.log(df["delivery_minutes"].to_numpy())  # log minutes

# ---- Step 3: 8,000 / 2,000 split -----------------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(
    X.to_numpy(), y, test_size=2000, random_state=SEED)

# Standardize with training rows only (mean 0, std 1), as in the deck.
x_mu, x_sd = X_tr.mean(0), X_tr.std(0)
X_tr, X_te = (X_tr - x_mu) / x_sd, (X_te - x_mu) / x_sd
y_mu, y_sd = y_tr.mean(), y_tr.std()
y_tr, y_te = (y_tr - y_mu) / y_sd, (y_te - y_mu) / y_sd
print("train / test rows:", len(X_tr), len(X_te))

rows = []  # every score goes here, then to a CSV

# ---- Step 4: linear baseline ---------------------------------------------
lin = LinearRegression().fit(X_tr, y_tr)
lin_test = r2_score(y_te, lin.predict(X_te))
print("linear regression test R2:", round(lin_test, 3))
rows.append({"model": "linear_regression", "max_depth": None,
             "split": "test", "r2": lin_test})

# ---- Step 5: max_depth sweep on a validation split -----------------------
X_fit, X_val, y_fit, y_val = train_test_split(
    X_tr, y_tr, test_size=1600, random_state=SEED)

print("\ndepth  train R2  val R2")
for depth in range(2, 13):
    tree = DecisionTreeRegressor(max_depth=depth, random_state=SEED)
    tree.fit(X_fit, y_fit)
    fit_r2 = r2_score(y_fit, tree.predict(X_fit))
    val_r2 = r2_score(y_val, tree.predict(X_val))
    print(f"{depth:>5}  {fit_r2:8.3f}  {val_r2:6.3f}")
    rows.append({"model": "decision_tree", "max_depth": depth,
                 "split": "train_6400", "r2": fit_r2})
    rows.append({"model": "decision_tree", "max_depth": depth,
                 "split": "val_1600", "r2": val_r2})

val = pd.DataFrame([r for r in rows if r["split"] == "val_1600"])
best_depth = int(val.loc[val["r2"].idxmax(), "max_depth"])
print("chosen max_depth (best validation R2):", best_depth)

# ---- Step 6: refit on all training rows, score the test set once ---------
tree = DecisionTreeRegressor(max_depth=best_depth, random_state=SEED)
tree.fit(X_tr, y_tr)
tree_test = r2_score(y_te, tree.predict(X_te))
print("decision tree test R2:", round(tree_test, 3), "| leaves:", tree.get_n_leaves())
rows.append({"model": "decision_tree_chosen", "max_depth": best_depth,
             "split": "test", "r2": tree_test})

# Which inputs the tree leans on most
imp = pd.Series(tree.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\ntop inputs by importance:")
print(imp.head(6).round(3).to_string())

# ---- Step 7: save scores -------------------------------------------------
RESULTS.mkdir(exist_ok=True)
out = RESULTS / f"decision_tree_{date.today().isoformat()}.csv"
pd.DataFrame(rows).astype({"max_depth": "Int64"}).assign(r2=lambda t: t["r2"].round(4)).to_csv(out, index=False)
print("\nsaved:", out)