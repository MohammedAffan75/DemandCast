"""DemandCast: retail demand forecasting on the M5 dataset.

Compares a seasonal-naive baseline, LightGBM and a PyTorch LSTM with rolling-origin
(time-based) backtesting, scored by WAPE, then evaluates a simple weekly replenishment
policy built from each model's forecasts.

Usage:
  python demandcast.py --download-data               # download M5 data, then run
  python demandcast.py --data-dir data/m5            # use an existing local copy
  python demandcast.py --synthetic --skip-lstm       # quick smoke test on fake data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

H = 28  # forecast horizon (days)


# ------------------------------------------------------------------ data
def load_m5(data_dir, store="CA_1", n_items=300, n_days=730):
    d = Path(data_dir)
    f = next((d / n for n in ("sales_train_evaluation.csv", "sales_train_validation.csv")
              if (d / n).exists()), None)
    if f is None:
        raise SystemExit(f"No sales_train_*.csv found in {d}")
    s = pd.read_csv(f)
    s = s[s.store_id == store]
    dcols = sorted([c for c in s.columns if c.startswith("d_")], key=lambda c: int(c[2:]))[-n_days:]
    s = s.assign(total=s[dcols].sum(axis=1)).nlargest(n_items, "total").reset_index(drop=True)

    cal = pd.read_csv(d / "calendar.csv", parse_dates=["date"]).set_index("d").loc[dcols]
    pr = pd.read_csv(d / "sell_prices.csv")
    pr = pr[pr.store_id == store]
    wide = pr.pivot(index="item_id", columns="wm_yr_wk", values="sell_price").reindex(s["item_id"])
    price = wide.reindex(columns=cal["wm_yr_wk"].to_numpy()).to_numpy(float)
    price = pd.DataFrame(price.T).ffill().bfill().to_numpy().T
    price = np.where(np.isnan(price), np.nanmedian(price), price)

    state = store.split("_")[0]
    return dict(
        y=s[dcols].to_numpy(float), price=price,
        dow=cal["date"].dt.dayofweek.to_numpy(), dom=cal["date"].dt.day.to_numpy(),
        month=cal["date"].dt.month.to_numpy(),
        snap=cal[f"snap_{state}"].to_numpy(float),
        event=cal["event_name_1"].notna().to_numpy(float),
        dept=s["dept_id"].astype("category").cat.codes.to_numpy(),
        cat=s["cat_id"].astype("category").cat.codes.to_numpy(),
    )


def synthetic(n_items=60, n_days=500, seed=0):
    """Fake M5-like data. ONLY for checking that the code runs; never report its results."""
    r = np.random.default_rng(seed)
    t = np.arange(n_days)
    dow, dom, month = (t + 5) % 7, (t % 30) + 1, ((t // 30) % 12) + 1
    snap = (dom <= 10).astype(float)
    event = (r.random(n_days) < 0.03).astype(float)
    base = r.gamma(2, 2, n_items)[:, None] + 0.5
    price = r.uniform(2, 10, (n_items, 1)) * (1 - 0.1 * (r.random((n_items, n_days)) < 0.05))
    lam = (base * (1 + 0.4 * np.sin(2 * np.pi * dow / 7)) * (1 + 0.2 * snap)
           * (price / price.mean(1, keepdims=True)) ** -0.8)
    y = r.poisson(np.clip(lam, 0.05, None)).astype(float)
    return dict(y=y, price=price, dow=dow, dom=dom, month=month, snap=snap, event=event,
                dept=r.integers(0, 3, n_items), cat=r.integers(0, 3, n_items))


# ------------------------------------------------------------------ features
def build_frame(P):
    """Direct 28-day-horizon features: every lag/rolling stat is shifted by >= 28 days,
    so features for any day in a forecast window only use data known at the forecast origin."""
    n, T = P["y"].shape
    Y = pd.DataFrame(P["y"].T)  # T x n
    f = {}
    for k in (28, 35, 42, 56):
        f[f"lag_{k}"] = Y.shift(k).to_numpy().T.ravel()
    base = Y.shift(28)
    for w in (7, 28):
        f[f"rmean_{w}"] = base.rolling(w).mean().to_numpy().T.ravel()
        f[f"rstd_{w}"] = base.rolling(w).std().to_numpy().T.ravel()
    pr = pd.DataFrame(P["price"].T)
    f["price"] = P["price"].ravel()
    f["price_rel"] = (pr / pr.rolling(28, min_periods=1).mean()).to_numpy().T.ravel()
    for name in ("dow", "dom", "month", "snap", "event"):
        f[name] = np.tile(P[name], n)
    f["item_idx"] = np.repeat(np.arange(n), T)
    f["dept"] = np.repeat(P["dept"], T)
    f["cat"] = np.repeat(P["cat"], T)
    df = pd.DataFrame(f)
    df["t"] = np.tile(np.arange(T), n)
    df["y"] = P["y"].ravel()
    return df.dropna().reset_index(drop=True)


# ------------------------------------------------------------------ models
def seasonal_naive(y, origin):
    last = y[:, origin - 7:origin]
    return np.tile(last, int(np.ceil(H / 7)))[:, :H]


def run_lgbm(df, feats, origin, n, seed):
    import lightgbm as lgb
    tr = df[df.t < origin]
    te = df[(df.t >= origin) & (df.t < origin + H)]
    m = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.1, n_estimators=400,
                          learning_rate=0.05, num_leaves=63, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=seed, verbose=-1)
    m.fit(tr[feats], tr["y"], categorical_feature=["item_idx", "dept", "cat"])
    out = np.zeros((n, H))
    out[te.item_idx.to_numpy(), te.t.to_numpy() - origin] = np.clip(m.predict(te[feats]), 0, None)
    return out, pd.Series(m.feature_importances_, index=feats)


def run_lstm(P, origin, seed, epochs=12, L=56, stride=3):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed)
    np.random.seed(seed)
    n, T = P["y"].shape

    price_rel = P["price"] / pd.DataFrame(P["price"].T).rolling(28, min_periods=1).mean().to_numpy().T
    ang = 2 * np.pi * P["dow"] / 7
    shared = np.stack([P["snap"], P["event"], np.sin(ang), np.cos(ang)], 1)          # (T, 4)
    cov = np.concatenate([np.broadcast_to(shared, (n, T, 4)), price_rel[..., None]], 2).astype(np.float32)
    y = P["y"].astype(np.float32)

    def make(origins):
        E, Fu, Tg, S, I = [], [], [], [], []
        for o in origins:
            past = y[:, o - L:o]
            s = past.mean(1) + 1.0
            E.append(np.concatenate([(past / s[:, None])[..., None], cov[:, o - L:o]], 2))
            Fu.append(cov[:, o:o + H].reshape(n, -1))
            Tg.append(y[:, o:o + H] / s[:, None])
            S.append(s)
            I.append(np.arange(n))
        cat = lambda a: torch.tensor(np.concatenate(a))
        return cat(E), cat(Fu), cat(Tg), cat(S), cat(I).long()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n, 8)
            self.lstm = nn.LSTM(6, 64, batch_first=True)
            self.head = nn.Sequential(nn.Linear(64 + 8 + 5 * H, 128), nn.ReLU(),
                                      nn.Dropout(0.1), nn.Linear(128, H))

        def forward(self, e, f, i):
            _, (h, _) = self.lstm(e)
            return F.softplus(self.head(torch.cat([h[-1], self.emb(i), f], 1)))

    train_origins = list(range(L, origin - H + 1, stride))   # targets end before `origin`
    E, Fu, Tg, _, I = make(train_origins)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(E))
        tot = 0.0
        for b in range(0, len(E), 512):
            idx = perm[b:b + 512]
            opt.zero_grad()
            loss = F.mse_loss(net(E[idx], Fu[idx], I[idx]), Tg[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"    LSTM epoch {ep + 1}/{epochs} train loss {tot / len(E):.4f}", flush=True)
    net.eval()
    Et, Ft, _, St, It = make([origin])
    with torch.no_grad():
        pred = net(Et, Ft, It).numpy() * St.numpy()[:, None]
    return np.clip(pred, 0, None)


# ------------------------------------------------------------------ metrics / policy
def wape(a, p):
    return np.abs(a - p).sum() / a.sum()


def policy_eval(actual, preds, resid_sigma, z=1.645):
    """Weekly order-up-to policy on the last fold: forecast demand + z * sigma * sqrt(7)."""
    rows = []
    for name, p in preds.items():
        sig = resid_sigma[name][:, None]
        stockouts, ordered, demand = 0, 0.0, 0.0
        for w in range(H // 7):
            sl = slice(7 * w, 7 * w + 7)
            up_to = p[:, sl].sum(1, keepdims=True) + z * sig * np.sqrt(7)
            a = actual[:, sl].sum(1, keepdims=True)
            stockouts += (a > up_to).sum()
            ordered += up_to.sum()
            demand += a.sum()
        rows.append(dict(model=name, stockout_rate=stockouts / (actual.shape[0] * (H // 7)),
                         units_ordered_per_unit_demand=ordered / demand))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/")
    ap.add_argument("--store", default="CA_1")
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--n-days", type=int, default=730)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    ap.add_argument("--synthetic", action="store_true", help="smoke test on fake data")
    ap.add_argument("--download-data", action="store_true",
                    help="download the M5 competition files with kagglehub")
    ap.add_argument("--skip-lstm", action="store_true")
    a = ap.parse_args()
    if a.synthetic and a.download_data:
        ap.error("--synthetic and --download-data cannot be used together")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.synthetic:
        P = synthetic()
    else:
        data_dir = a.data_dir
        if a.download_data:
            import kagglehub
            data_dir = kagglehub.competition_download("m5-forecasting-accuracy")
            print(f"Path to competition files: {data_dir}")
        P = load_m5(data_dir, a.store, a.n_items, a.n_days)
    n, T = P["y"].shape
    print(f"Panel: {n} items x {T} days" + ("  [SYNTHETIC - do not report]" if a.synthetic else ""))
    df = build_frame(P)
    feats = [c for c in df.columns if c not in ("t", "y")]
    starts = [T - H * (a.folds - k) for k in range(a.folds)]

    fold_rows, store = [], {}
    for fi, o in enumerate(starts):
        actual = P["y"][:, o:o + H]
        preds = {"Seasonal Naive": seasonal_naive(P["y"], o)}
        print(f"Fold {fi + 1}/{a.folds}: origin day {o}", flush=True)
        preds["LightGBM"], imp = run_lgbm(df, feats, o, n, a.seed)
        if not a.skip_lstm:
            preds["LSTM"] = run_lstm(P, o, a.seed, epochs=a.epochs)
        for name, p in preds.items():
            fold_rows.append(dict(fold=fi + 1, model=name, wape=wape(actual, p),
                                  rmse=np.sqrt(((actual - p) ** 2).mean()),
                                  bias=(p.sum() - actual.sum()) / actual.sum()))
        store[fi] = (actual, preds)
        if fi == a.folds - 1:
            imp.sort_values(ascending=False).to_csv(out / "lightgbm_feature_importance.csv")

    per_fold = pd.DataFrame(fold_rows)
    per_fold.to_csv(out / "per_fold_metrics.csv", index=False)
    summ = per_fold.groupby("model")[["wape", "rmse", "bias"]].mean().reset_index()
    base = summ.loc[summ.model == "Seasonal Naive", "wape"].iloc[0]
    summ["wape_improvement_vs_naive_pct"] = (1 - summ["wape"] / base) * 100
    summ = summ.sort_values("wape")
    summ.to_csv(out / "summary.csv", index=False)
    print("\n=== Mean over folds ===\n" + summ.round(4).to_string(index=False))

    # replenishment policy on the final fold, sigma estimated from earlier folds
    last_actual, last_preds = store[a.folds - 1]
    sigma = {}
    for name in last_preds:
        res = [(store[k][0] - store[k][1][name]) for k in range(a.folds - 1)] or [last_actual - last_preds[name]]
        sigma[name] = np.concatenate(res, axis=1).std(axis=1)
    pol = policy_eval(last_actual, last_preds, sigma)
    pol.to_csv(out / "inventory_policy.csv", index=False)
    print("\n=== Weekly order-up-to policy (final fold, 95% target) ===\n" + pol.round(4).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = np.argsort(-last_actual.sum(1))[:3]
        fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for ax, i in zip(axs, top):
            ax.plot(last_actual[i], "k", label="actual")
            for name, p in last_preds.items():
                ax.plot(p[i], label=name)
            ax.set_ylabel(f"item {i}")
        axs[0].legend(ncol=4)
        axs[-1].set_xlabel("day in final backtest window")
        fig.tight_layout()
        fig.savefig(out / "forecast_vs_actual.png", dpi=120)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
