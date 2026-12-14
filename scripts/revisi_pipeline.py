# -*- coding: utf-8 -*-
# Eksperimen tambahan untuk revisi bit-Tech (Reviewer B3, B7, B10, B11 dan Reviewer A5/A7).
# Pipeline identik dengan notebook "Hybrid_ARIMA_TCN_Lengkap_Sesuai_Jurnal_BitTech.ipynb",
# hanya dibungkus menjadi fungsi agar dapat dijalankan dengan orde ARIMA, periode awal data,
# seed, jendela kalibrasi, dan konstanta shrinkage yang berbeda.
import os, copy, random, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from statsmodels.tsa.arima.model import ARIMA
warnings.filterwarnings('ignore')
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

DATA_NAME = 'Volume_Pemakaian_Air_Harian_2021-2025.xlsx'
ROOT = next((p for p in [Path.cwd(), Path.home() / 'Downloads', Path('/content'), Path('/mnt/data')]
             if (p / DATA_NAME).exists()), None)
if ROOT is None:
    raise FileNotFoundError(f'Letakkan {DATA_NAME} di folder yang sama dengan notebook ini.')
OUT = ROOT / 'Hasil_Revisi_Reviewer'
OUT.mkdir(exist_ok=True)
df = pd.read_excel(ROOT / DATA_NAME)
DATES_ALL = pd.to_datetime(df.iloc[:, 0]).reset_index(drop=True)
SERIES_ALL = np.asarray(df.iloc[:, 1], float) / 1e6
H = 7


def met(a, p):
    a = np.asarray(a) * 1e6; p = np.asarray(p) * 1e6; e = a - p
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt(np.mean(e ** 2))),
                ME=float(e.mean()), MAPE=float((np.abs(e) / a).mean() * 100))


CONFIGS = [
    dict(name='resid_basic', lookback=14, filters=32, kernel=3, lr=.0005, target=False, calendar=False, futurecal=False, base=False),
    dict(name='resid_y_base', lookback=14, filters=32, kernel=3, lr=.0005, target=True, calendar=False, futurecal=False, base=True),
    dict(name='resid_y_cal', lookback=14, filters=32, kernel=3, lr=.0005, target=True, calendar=True, futurecal=True, base=True),
    dict(name='resid_y_cal_30', lookback=30, filters=32, kernel=3, lr=.0005, target=True, calendar=True, futurecal=True, base=True),
    dict(name='resid_y_cal_30_lr', lookback=30, filters=16, kernel=2, lr=.001, target=True, calendar=True, futurecal=True, base=True),
    dict(name='resid_y_cal_7', lookback=7, filters=32, kernel=2, lr=.001, target=True, calendar=True, futurecal=True, base=True),
    dict(name='resid_y_no_future', lookback=14, filters=32, kernel=2, lr=.001, target=True, calendar=True, futurecal=False, base=False),
    dict(name='resid_y_cal_14deep', lookback=14, filters=64, kernel=2, lr=.0005, target=True, calendar=True, futurecal=True, base=True),
]


class Causal(nn.Module):
    def __init__(self, a, b, k, d):
        super().__init__(); self.pad = (k - 1) * d; self.conv = nn.Conv1d(a, b, k, dilation=d)
    def forward(self, x): return self.conv(F.pad(x, (self.pad, 0)))


class Block(nn.Module):
    def __init__(self, a, b, k, d, drop):
        super().__init__(); self.a = Causal(a, b, k, d); self.b = Causal(b, b, k, d)
        self.skip = nn.Conv1d(a, b, 1) if a != b else nn.Identity(); self.drop = nn.Dropout(drop)
    def forward(self, x):
        z = self.drop(F.relu(self.a(x))); z = self.drop(F.relu(self.b(z)))
        return F.relu(self.skip(x) + z)


class TCNResidual(nn.Module):
    def __init__(self, channels=2, filters=32, kernel=3, drop=.15, with_calendar=False, with_base=False):
        super().__init__(); self.with_calendar = with_calendar; self.with_base = with_base
        blocks = []; ch = channels
        for d in [1, 2, 4, 8]:
            blocks.append(Block(ch, filters, kernel, d, drop)); ch = filters
        self.body = nn.Sequential(*blocks)
        self.fc = nn.Linear(filters + (H * 6 if with_calendar else 0) + (H if with_base else 0), H)
    def forward(self, x, fb, ft):
        rep = self.body(x.transpose(1, 2))[:, :, -1]; feats = [rep]
        if self.with_calendar: feats.append(ft.reshape(len(ft), -1))
        if self.with_base: feats.append(fb)
        return self.fc(torch.cat(feats, dim=1))


def run_pipeline(order=(1, 0, 1), start_date='2021-01-01', seed=42, select_config=True,
                 fixed_config='resid_y_cal_14deep', shrink_k=50, tag='baseline', save=True, verbose=True):
    """Menjalankan seluruh pipeline hybrid secara kronologis; 2025 tidak dipakai untuk memilih apa pun."""
    t0 = time.time()
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    keep = (DATES_ALL >= pd.Timestamp(start_date)).to_numpy()
    dates = DATES_ALL[keep].reset_index(drop=True); series = SERIES_ALL[keep]
    idx = lambda d: int(np.where(dates == pd.Timestamp(d))[0][0])
    train_end = idx('2024-12-31') + 1; val_start = idx('2024-09-01'); cal_start = idx('2024-11-01')
    first_origin = 364  # satu tahun pertama hanya untuk estimasi awal ARIMA

    # Kalender deterministik
    s = dates
    doy = s.dt.dayofyear.to_numpy(float); dim = s.dt.days_in_month.to_numpy(float)
    dom = s.dt.day.to_numpy(float); dow = s.dt.dayofweek.to_numpy(float)
    CALS = np.stack([np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25), np.sin(2*np.pi*dom/dim),
                     np.cos(2*np.pi*dom/dim), np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7)], 1).astype('float32')

    # ARIMA rolling-origin pada data pelatihan (refit tiap 90 hari, sama dengan notebook asli)
    hist_base = {}; e1 = np.full(len(series), np.nan)
    fit = lambda n, it: ARIMA(series[:n], order=order, enforce_stationarity=False,
                              enforce_invertibility=False).fit(method_kwargs={'maxiter': it})
    res = fit(first_origin + 1, 100)
    for t in range(first_origin, train_end):
        hist_base[t] = np.asarray(res.forecast(H), float)
        if t + 1 < train_end:
            e1[t + 1] = series[t + 1] - hist_base[t][0]
            res = fit(t + 2, 100) if (t + 1 - first_origin) % 90 == 0 else res.extend([series[t + 1]])

    class Prep:
        def __init__(self, i):
            self.y_mu = float(series[:i].mean()); self.y_std = float(series[:i].std())
            er = e1[:i]; er = er[np.isfinite(er)]; self.e_mu = float(er.mean()); self.e_std = max(float(er.std()), 1e-6)
        def make(self, origs, lookback, use_target, include_cal):
            x = []; fb = []; ft = []; tar = []
            for t in origs:
                er = e1[t - lookback + 1:t + 1]
                if not np.isfinite(er).all(): continue
                cols = [(er - self.e_mu) / self.e_std]
                if use_target: cols.append((series[t - lookback + 1:t + 1] - self.y_mu) / self.y_std)
                if include_cal: cols.extend([CALS[t - lookback + 1:t + 1, c] for c in range(6)])
                x.append(np.stack(cols, 1)); fb.append((hist_base[t] - self.y_mu) / self.y_std)
                ft.append(CALS[t + 1:t + H + 1])
                tar.append((series[t + 1:t + H + 1] - hist_base[t]) / self.e_std)
            return tuple(np.asarray(k, dtype=np.float32) for k in (x, fb, ft, tar))

    def build(cfg, nfeat):
        return TCNResidual(nfeat, cfg['filters'], cfg['kernel'], cfg.get('drop', .15), cfg['futurecal'], cfg['base'])

    def train_net(cfg, tr_o, va_o, pre, max_ep=70, patience=10):
        torch.manual_seed(seed)
        tr = pre.make(tr_o, cfg['lookback'], cfg['target'], cfg['calendar'])
        va = pre.make(va_o, cfg['lookback'], cfg['target'], cfg['calendar'])
        net = build(cfg, tr[0].shape[-1])
        opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'], weight_decay=1e-5)
        loader = DataLoader(TensorDataset(*(torch.tensor(a) for a in tr)), batch_size=128, shuffle=True)
        v = tuple(torch.tensor(a) for a in va); best = float('inf'); best_ep = 0; state = None; stale = 0
        for ep in range(1, max_ep + 1):
            net.train()
            for xb, bb, tb, yb in loader:
                opt.zero_grad(); F.mse_loss(net(xb, bb, tb), yb).backward(); opt.step()
            net.eval()
            with torch.no_grad(): vv = F.mse_loss(net(v[0], v[1], v[2]), v[3]).item()
            if vv < best - 1e-6: best = vv; best_ep = ep; state = copy.deepcopy(net.state_dict()); stale = 0
            else:
                stale += 1
                if stale >= patience: break
        net.load_state_dict(state); return net, best_ep

    def fixed_net(cfg, tr_o, pre, epochs):
        torch.manual_seed(seed)
        tr = pre.make(tr_o, cfg['lookback'], cfg['target'], cfg['calendar'])
        net = build(cfg, tr[0].shape[-1])
        opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'], weight_decay=1e-5)
        loader = DataLoader(TensorDataset(*(torch.tensor(a) for a in tr)), batch_size=128, shuffle=True)
        for _ in range(epochs):
            net.train()
            for xb, bb, tb, yb in loader:
                opt.zero_grad(); F.mse_loss(net(xb, bb, tb), yb).backward(); opt.step()
        return net

    def forecasts(net, cfg, pre, origins, base_ref):
        net.eval(); xs, bs, ts, _ = pre.make(origins, cfg['lookback'], cfg['target'], cfg['calendar'])
        with torch.no_grad(): r = net(torch.tensor(xs), torch.tensor(bs), torch.tensor(ts)).numpy() * pre.e_std
        return (np.stack([series[t + 1:t + H + 1] for t in origins]), np.stack([base_ref[t] for t in origins]), r)

    start_origin = first_origin + 61
    train_orgs = np.arange(start_origin, val_start - H)        # target berakhir 31 Agu 2024 (purging 7 hari)
    select_orgs = np.arange(val_start - 1, cal_start - H)      # target 1 Sep - 31 Okt 2024
    cal_orgs = np.arange(cal_start - 1, train_end - H)         # target 1 Nov - 31 Des 2024
    pre = Prep(val_start)

    selection = []
    cands = CONFIGS if select_config else [c for c in CONFIGS if c['name'] == fixed_config]
    for cfg in cands:
        net, ep = train_net(cfg, train_orgs, select_orgs, pre)
        tv, bv, cv = forecasts(net, cfg, pre, select_orgs, hist_base)
        m = met(tv, bv + cv)
        selection.append(dict(name=cfg['name'], cfg=cfg, epochs=ep, RMSE=m['RMSE'], MAPE=m['MAPE'],
                              base_RMSE=met(tv, bv)['RMSE'], base_MAPE=met(tv, bv)['MAPE']))
    selection = sorted(selection, key=lambda r: r['RMSE'])   # kriteria pra-ditetapkan: RMSE Sep-Okt 2024
    chosen = selection[0]['cfg']; best_ep = selection[0]['epochs']

    model_precal = fixed_net(chosen, train_orgs, pre, best_ep)
    true_c, base_c, corr_c = forecasts(model_precal, chosen, pre, cal_orgs, hist_base)
    alpha_raw = (corr_c * (true_c - base_c)).sum(0) / (np.square(corr_c).sum(0) + 1e-12)
    alpha = np.clip(alpha_raw, 0, 1.3) * len(cal_orgs) / (len(cal_orgs) + shrink_k)

    full_prep = Prep(train_end)
    model_final = fixed_net(chosen, np.arange(start_origin, train_end - H), full_prep, best_ep)

    base_2025 = {}
    res = fit(train_end, 120)
    test_origins = np.arange(train_end - 1, len(series) - H)
    for t in test_origins:
        if t > train_end - 1: res = res.extend([series[t]])
        base_2025[t] = np.asarray(res.forecast(H), float)
        if t + 1 < len(series): e1[t + 1] = series[t + 1] - base_2025[t][0]
    hist_base.update(base_2025)
    truth_t, base_t, corr_t = forecasts(model_final, chosen, full_prep, test_origins, base_2025)
    hybrid_t = base_t + alpha[None, :] * corr_t

    # Stabilitas bobot (Reviewer B10): jendela kalibrasi dan fungsi objektif alternatif.
    # Semua bobot alternatif dihitung dari data 2024 saja, lalu dievaluasi pada 2025 secara terpisah.
    true_s, base_s, corr_s = forecasts(model_precal, chosen, pre, select_orgs, hist_base)
    def wls(c, r, w=None):
        w = np.ones_like(c) if w is None else w
        return (w * c * r).sum(0) / ((w * c * c).sum(0) + 1e-12)
    windows = {'NovDec': (true_c, base_c, corr_c), 'SepOct': (true_s, base_s, corr_s),
               'SepDec': (np.vstack([true_s, true_c]), np.vstack([base_s, base_c]), np.vstack([corr_s, corr_c]))}
    weight_variants = {}
    for wname, (tt, bb, cc) in windows.items():
        n = len(tt)
        for obj in ['squared', 'relative']:   # relative = kuadrat galat persentase (bobot 1/y^2), selaras dengan MAPE
            raw = wls(cc, tt - bb, None if obj == 'squared' else 1 / tt ** 2)
            for k in [0, 25, 50, 100]:
                a = np.clip(raw, 0, 1.3) * n / (n + k)
                weight_variants[f'{wname}|{obj}|k={k}'] = dict(alpha=a.tolist(), test_MAPE=met(truth_t, base_t + a[None, :] * corr_t)['MAPE'])

    result = dict(tag=tag, order=list(order), start_date=start_date, seed=seed, shrink_k=shrink_k,
                  chosen=chosen['name'], epochs=best_ep, alpha_raw=alpha_raw.tolist(), alpha=alpha.tolist(),
                  selection=[{k: v for k, v in r.items() if k != 'cfg'} for r in selection],
                  cal_base=met(true_c, base_c), cal_hybrid=met(true_c, base_c + alpha[None, :] * corr_c),
                  test_arima=met(truth_t, base_t), test_hybrid=met(truth_t, hybrid_t),
                  test_hybrid_unweighted=met(truth_t, base_t + corr_t),
                  perh_MAPE_arima=[met(truth_t[:, h], base_t[:, h])['MAPE'] for h in range(H)],
                  perh_MAPE_hybrid=[met(truth_t[:, h], hybrid_t[:, h])['MAPE'] for h in range(H)],
                  weight_variants=weight_variants,
                  seconds=round(time.time() - t0, 1))
    if save:
        rows = [dict(tanggal_origin=dates.iloc[t].date().isoformat(), tanggal_target=dates.iloc[t + h + 1].date().isoformat(),
                     horizon=h + 1, target_m3=truth_t[i, h] * 1e6, ARIMA_m3=base_t[i, h] * 1e6,
                     koreksi_TCN_mentah_m3=corr_t[i, h] * 1e6, prediksi_hybrid_m3=hybrid_t[i, h] * 1e6)
                for i, t in enumerate(test_origins) for h in range(H)]
        pd.DataFrame(rows).to_csv(OUT / f'prediksi_{tag}.csv', index=False)
        # kalibrasi mentah disimpan agar stabilitas bobot dapat dianalisis ulang
        np.savez(OUT / f'kalibrasi_{tag}.npz', true_c=true_c, base_c=base_c, corr_c=corr_c)
        json.dump(result, open(OUT / f'ringkasan_{tag}.json', 'w'), indent=1)
    if verbose:
        print(f"[{tag}] {result['seconds']} s | konfigurasi={result['chosen']} ep={best_ep} | "
              f"MAPE ARIMA={result['test_arima']['MAPE']:.4f} hybrid={result['test_hybrid']['MAPE']:.4f} | "
              f"alpha={np.round(alpha, 4).tolist()}", flush=True)
    return result


def run_direct_tcn(seed=42, start_date='2021-01-01', filters=32, lr=.001, epochs=10, lookback=14,
                   with_calendar=False, tag='tcn'):
    """TCN tunggal. with_calendar=True memberi masukan kalender yang sama dengan TCN residual (Reviewer B11)."""
    torch.manual_seed(seed); np.random.seed(seed)
    keep = (DATES_ALL >= pd.Timestamp(start_date)).to_numpy()
    dates = DATES_ALL[keep].reset_index(drop=True); series = SERIES_ALL[keep]
    train_end = int(np.where(dates == pd.Timestamp('2024-12-31'))[0][0]) + 1
    s = dates; doy = s.dt.dayofyear.to_numpy(float); dim = s.dt.days_in_month.to_numpy(float)
    dom = s.dt.day.to_numpy(float); dow = s.dt.dayofweek.to_numpy(float)
    CALS = np.stack([np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25), np.sin(2*np.pi*dom/dim),
                     np.cos(2*np.pi*dom/dim), np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7)], 1).astype('float32')
    mu = float(series[:train_end].mean()); sd = float(series[:train_end].std())

    class Direct(nn.Module):
        def __init__(self, ch):
            super().__init__(); blocks = []; c = ch
            for d in [1, 2, 4, 8]: blocks.append(Block(c, filters, 2, d, .2)); c = filters
            self.body = nn.Sequential(*blocks); self.head = nn.Linear(filters + (H * 6 if with_calendar else 0), H)
        def forward(self, x, ft):
            rep = self.body(x.transpose(1, 2))[:, :, -1]
            return self.head(torch.cat([rep, ft.reshape(len(ft), -1)], 1) if with_calendar else rep)

    def make(origs):
        X = []; FT = []; Y = []
        for t in origs:
            cols = [(series[t - lookback + 1:t + 1] - mu) / sd]
            if with_calendar: cols += [CALS[t - lookback + 1:t + 1, c] for c in range(6)]
            X.append(np.stack(cols, 1)); FT.append(CALS[t + 1:t + H + 1]); Y.append((series[t + 1:t + H + 1] - mu) / sd)
        return [torch.tensor(np.asarray(a, dtype=np.float32)) for a in (X, FT, Y)]

    X, FT, Y = make(range(lookback - 1, train_end - H))
    net = Direct(X.shape[-1]); opt = torch.optim.Adam(net.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(X, FT, Y), batch_size=256, shuffle=True)
    for _ in range(epochs):
        net.train()
        for xb, fb, yb in loader: opt.zero_grad(); F.mse_loss(net(xb, fb), yb).backward(); opt.step()
    test_origins = np.arange(train_end - 1, len(series) - H)
    Xt, FTt, Yt = make(test_origins); net.eval()
    with torch.no_grad(): pred = net(Xt, FTt).numpy() * sd + mu
    truth = Yt.numpy() * sd + mu
    r = dict(tag=tag, seed=seed, start_date=start_date, filters=filters, lr=lr, epochs=epochs, calendar=with_calendar,
             test=met(truth, pred), perh_MAPE=[met(truth[:, h], pred[:, h])['MAPE'] for h in range(H)])
    pd.DataFrame(pred * 1e6).to_csv(OUT / f'prediksi_{tag}.csv', index=False)
    json.dump(r, open(OUT / f'ringkasan_{tag}.json', 'w'), indent=1)
    print(f"[{tag}] MAPE={r['test']['MAPE']:.4f}", flush=True)
    return r
