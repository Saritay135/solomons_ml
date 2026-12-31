"""SLM tests on the fake courier data (plaintext only, option 1 of slm_test_plan.md).

Run (from this folder, inside the ~/seal venv):
    python slm_model.py --step sentences      # print 5 example sentences, check no leakage
    python slm_model.py --step A              # sentence embedding + ridge
    python slm_model.py --step B              # embedding + the 18 normal inputs + ridge
    python slm_model.py --step C --seed 0     # fine-tune a small model (repeat with 1 and 2)
    python slm_model.py --step C --quick      # 1-minute smoke test of C (not a real score)

Needs: torch, sentence-transformers, transformers, scikit-learn, pandas, numpy.
Reads ../decision_tree/fake_deliveries.csv. Appends scores to results/slm_<date>.csv.

Steps 1-3 are the same as decision_tree.py / random_forest.py / xgboost_model.py:
  1. Load the data, drop delivery_id, drive_minutes, dwell_minutes (leakage).
  2. 18 inputs (log1p distance and weight, one-hot zone/vehicle/weather);
     target = log(delivery_minutes), standardized on the training rows.
  3. 8,000 train / 2,000 test, random_state=0. Linear baseline should print 0.707.
  4. Turn every row into one sentence (only the 12 allowed columns).
  A. Embed the sentences with all-MiniLM-L6-v2 (frozen), ridge regression on top.
  B. Same embedding next to the 18 inputs, ridge regression on top.
  C. Fine-tune the same small model with one number as output.
Tuning (ridge strength, best epoch) uses only the 1,600 validation rows cut
from the training rows. The test set is scored once per run.
"""
import argparse
import os
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "fake_deliveries.csv"
RESULTS = HERE / "results"
CACHE = HERE / "cache"
SPLIT_SEED = 0                      # same split as every other model, never change
# ~22M parameters, 384 numbers out. To try another model: SLM_MODEL=<name> python slm_model.py ...
SLM_NAME = os.environ.get("SLM_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LEAKY = ["delivery_id", "drive_minutes", "dwell_minutes"]

p = argparse.ArgumentParser()
p.add_argument("--step", required=True, choices=["sentences", "A", "B", "C"])
p.add_argument("--seed", type=int, default=0, help="training seed for step C")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--quick", action="store_true", help="tiny run of step C to check it works")
args = p.parse_args()

# ---- Step 1: load the data ------------------------------------------------
df = pd.read_csv(DATA)
df = df.drop(columns=LEAKY)

# ---- Step 2: inputs and target -------------------------------------------
numeric = ["driver_experience_yrs", "distance_km", "weight_kg", "hour",
           "is_rush_hour", "is_holiday", "parcel_locker_used",
           "stops_on_route", "traffic_index"]
categorical = ["zone", "vehicle", "weather"]
X = df[numeric].copy()
X["distance_km"] = np.log1p(X["distance_km"])
X["weight_kg"] = np.log1p(X["weight_kg"])
X = pd.concat([X, pd.get_dummies(df[categorical]).astype(float)], axis=1)
y = np.log(df["delivery_minutes"].to_numpy())
minutes = df["delivery_minutes"].to_numpy()


# ---- Step 4 (defined here, used below): one row -> one sentence ----------
def hour_text(h):
    h = int(h)
    if h == 0:
        return "12 am"
    if h < 12:
        return f"{h} am"
    return "12 pm" if h == 12 else f"{h - 12} pm"


def row_to_sentence(r):
    zone = {"city": "City", "suburb": "Suburb", "rural": "Rural"}[r.zone]
    vehicle = {"van": "van", "electric_van": "electric van", "bike": "bike"}[r.vehicle]
    weather = {"clear": "clear weather", "rain": "rain", "snow": "snow"}[r.weather]
    return (f"{zone} delivery by {vehicle} in {weather}. "
            f"Distance {r.distance_km:.2f} km, parcel {r.weight_kg:.2f} kg, "
            f"{hour_text(r.hour)}, {'rush hour' if r.is_rush_hour else 'not rush hour'}, "
            f"{'a holiday' if r.is_holiday else 'not a holiday'}, "
            f"{'parcel locker used' if r.parcel_locker_used else 'no parcel locker'}, "
            f"{int(r.stops_on_route)} {'stop' if r.stops_on_route == 1 else 'stops'} on the route, traffic index {r.traffic_index:.2f}, "
            f"driver has {r.driver_experience_yrs:.1f} years of experience.")


sentences = np.array([row_to_sentence(r) for r in df.itertuples()])

if args.step == "sentences":
    for s in sentences[:5]:
        print(s)
    bad = [c for c in LEAKY if c in " ".join(sentences[:100])]
    print("\nleaky column names found in sentences:", bad or "none")
    raise SystemExit

# ---- Step 3: 8,000 / 2,000 split (same as the tree models) ---------------
idx = np.arange(len(df))
i_tr, i_te = train_test_split(idx, test_size=2000, random_state=SPLIT_SEED)
i_fit, i_val = train_test_split(i_tr, test_size=1600, random_state=SPLIT_SEED)

Xn = X.to_numpy()
x_mu, x_sd = Xn[i_tr].mean(0), Xn[i_tr].std(0)
Xs = (Xn - x_mu) / x_sd
y_mu, y_sd = y[i_tr].mean(), y[i_tr].std()
ys = (y - y_mu) / y_sd

lin = LinearRegression().fit(Xs[i_tr], ys[i_tr])
print("linear regression test R2 (should be 0.707):",
      round(r2_score(ys[i_te], lin.predict(Xs[i_te])), 3))


def mae_minutes(rows, pred_std):
    """Undo the standardizing and the log, then average error in minutes."""
    return mean_absolute_error(minutes[rows], np.exp(pred_std * y_sd + y_mu))


def save(row):
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"slm_{date.today().isoformat()}.csv"
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print("saved row to", out)


device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# ---- Steps A and B: frozen embedding + ridge -----------------------------
if args.step in ("A", "B"):
    from sentence_transformers import SentenceTransformer

    CACHE.mkdir(exist_ok=True)
    emb_file = CACHE / (SLM_NAME.replace("/", "_") + "_embeddings.npy")
    slm = SentenceTransformer(SLM_NAME, device=device)
    if emb_file.exists():
        E = np.load(emb_file)
        print("loaded cached embeddings", E.shape)
    else:
        t0 = time.time()
        E = slm.encode(list(sentences), batch_size=64, show_progress_bar=True)
        print(f"embedded {len(E)} sentences in {time.time() - t0:.0f} s")
        np.save(emb_file, E)

    feats = E if args.step == "A" else np.hstack([E, Xs])
    print("inputs to ridge:", feats.shape[1])

    # pick the ridge strength on the 1,600 validation rows only
    best_alpha, best_val = None, -np.inf
    for alpha in [0.01, 0.1, 1, 10, 100, 1000]:
        m = Ridge(alpha=alpha).fit(feats[i_fit], ys[i_fit])
        v = r2_score(ys[i_val], m.predict(feats[i_val]))
        print(f"  alpha {alpha:>7}: validation R2 {v:.3f}")
        if v > best_val:
            best_alpha, best_val = alpha, v

    m = Ridge(alpha=best_alpha).fit(feats[i_tr], ys[i_tr])   # refit on all 8,000
    pred = m.predict(feats[i_te])
    test_r2 = r2_score(ys[i_te], pred)

    # time per prediction = embed one sentence + ridge, averaged over 200 rows
    t0 = time.time()
    for s in sentences[i_te[:200]]:
        slm.encode([s])
    ms = (time.time() - t0) / 200 * 1000
    n_params = sum(p.numel() for p in slm.parameters())

    print(f"\nTEST {args.step}: R2 {test_r2:.3f} (linear 0.707) | "
          f"MAE {mae_minutes(i_te, pred):.2f} min | alpha {best_alpha}")
    save({"test": args.step, "model": SLM_NAME + " frozen + ridge", "seed": "",
          "setting": f"alpha={best_alpha}", "val_r2": round(best_val, 4),
          "test_r2": round(test_r2, 4), "test_mae_min": round(mae_minutes(i_te, pred), 2),
          "slm_params": n_params, "ms_per_row": round(ms, 1), "device": device})

# ---- Step C: fine-tune the small model -----------------------------------
if args.step == "C":
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(SLM_NAME)

    class SLMRegressor(torch.nn.Module):
        """Small language model + one output number (mean of the token vectors -> linear)."""
        def __init__(self):
            super().__init__()
            self.body = AutoModel.from_pretrained(SLM_NAME)
            self.head = torch.nn.Linear(self.body.config.hidden_size, 1)

        def forward(self, enc):
            h = self.body(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1)
            return self.head(pooled).squeeze(-1)

    model = SLMRegressor().to(device)
    fit_rows, val_rows, test_rows = i_fit, i_val, i_te
    epochs = args.epochs
    if args.quick:   # just prove the code runs end to end
        fit_rows, val_rows, test_rows, epochs = i_fit[:256], i_val[:128], i_te[:128], 1

    def batches(rows, size, shuffle=False):
        rows = np.random.permutation(rows) if shuffle else rows
        for k in range(0, len(rows), size):
            b = rows[k:k + size]
            enc = tok(list(sentences[b]), padding=True, truncation=True,
                      max_length=96, return_tensors="pt").to(device)
            yield b, enc, torch.tensor(ys[b], dtype=torch.float32, device=device)

    def predict(rows):
        model.eval()
        out = []
        with torch.no_grad():
            for _, enc, _ in batches(rows, 128):
                out.append(model(enc).float().cpu().numpy())
        return np.concatenate(out)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(fit_rows) / 32))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))

    best_val, best_epoch, best_state = -np.inf, 0, None
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for _, enc, target in batches(fit_rows, 32, shuffle=True):
            loss = torch.nn.functional.mse_loss(model(enc), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        v = r2_score(ys[val_rows], predict(val_rows))
        print(f"  epoch {ep}: validation R2 {v:.3f}  ({time.time() - t_start:.0f} s so far)")
        if v > best_val:
            best_val, best_epoch = v, ep
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)          # keep the best epoch on validation
    pred = predict(test_rows)
    test_r2 = r2_score(ys[test_rows], pred)

    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for s in sentences[test_rows[:100]]:
            model(tok([s], return_tensors="pt").to(device))
    ms = (time.time() - t0) / 100 * 1000
    n_params = sum(p.numel() for p in model.parameters())

    label = "C-quick (not a real score)" if args.quick else "C"
    print(f"\nTEST {label}, seed {args.seed}: R2 {test_r2:.3f} (linear 0.707) | "
          f"MAE {mae_minutes(test_rows, pred):.2f} min | best epoch {best_epoch}")
    save({"test": label, "model": SLM_NAME + " fine-tuned", "seed": args.seed,
          "setting": f"lr=5e-5 batch=32 best_epoch={best_epoch}/{epochs}",
          "val_r2": round(best_val, 4), "test_r2": round(test_r2, 4),
          "test_mae_min": round(mae_minutes(test_rows, pred), 2),
          "slm_params": n_params, "ms_per_row": round(ms, 1), "device": device})
