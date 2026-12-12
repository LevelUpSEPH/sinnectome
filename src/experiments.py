"""Tüm deneyleri çalıştırır, grafikleri ve özet tabloyu results/ altına yazar.

    python -m src.experiments            # tüm deneyler, 10 tohum
    python -m src.experiments --seeds 3  # hızlı deneme
    python -m src.experiments --only basic reversal
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data_prep as dp
from .mushroom_body import MushroomBodyAgent
from .q_learning import QLearningAgent
from .tmaze_env import TMazeEnv, run_episode

RESULTS = dp.ROOT / "results"
AGENT_SEED_OFFSET = 10_000   # ortam ve ajan RNG'leri birbirinden bağımsız olmalı
COLORS = {"MB (connectome)": "#1f77b4", "MB (rastgele)": "#ff7f0e",
          "MB (derece-korumalı)": "#9467bd", "Q-learning": "#2ca02c"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------
# Kurulum
# ---------------------------------------------------------------------------

class Setup:
    def __init__(self):
        self.con, self.odor_table = dp.load()
        self.odors = {c: dp.glomerular_to_pn(self.odor_table[c], self.con)
                      for c in self.odor_table.columns}
        self.pair = (dp.ODOR_A, dp.ODOR_B)
        missing = [o for o in self.pair if o not in self.odors]
        if missing:  # B planı: tam profili olan iki farklı koku
            cols = list(self.odor_table.notna().mean().sort_values(ascending=False).index)
            self.pair = (cols[0], cols[1])
            print(f"Uyarı: {missing} veride yok, {self.pair} kullanılıyor.")
        self._shuffled: dict[tuple, dp.Connectome] = {}

    def agent(self, name: str, seed: int, **kw):
        s = seed + AGENT_SEED_OFFSET
        if name == "MB (connectome)":
            return MushroomBodyAgent(self.con, seed=s, **kw)
        if name in ("MB (rastgele)", "MB (derece-korumalı)"):
            key = (name, seed)
            if key not in self._shuffled:
                fn = dp.shuffled_connectome if name == "MB (rastgele)" else dp.degree_preserving_shuffle
                self._shuffled[key] = fn(self.con, seed)
            return MushroomBodyAgent(self._shuffled[key], seed=s, **kw)
        if name == "Q-learning":
            return QLearningAgent(seed=s, **kw)
        raise KeyError(name)

    def run(self, name: str, seed: int, n_trials: int, odors=None, pair=None,
            reward_odor=None, reversal_at: int | None = None, keep_paths=False,
            agent_kw=None, **env_kw) -> dict:
        odors = odors or self.odors
        pair = pair or self.pair
        reward_odor = reward_odor or pair[0]
        env_kw.setdefault("max_steps", env_kw.get("corridor_len", 3) + env_kw.get("arm_len", 3) + 30)
        env = TMazeEnv(odors, pair, reward_odor, seed=seed, **env_kw)
        ag = self.agent(name, seed, **(agent_kw or {}))
        correct, paths = np.zeros(n_trials, bool), []
        for t in range(n_trials):
            if reversal_at is not None and t == reversal_at:
                env.reward_odor = pair[1] if env.reward_odor == pair[0] else pair[0]
            res = run_episode(env, ag)
            correct[t] = res["correct"]
            if keep_paths:
                paths.append(res)
        return {"correct": correct, "paths": paths, "agent": ag}


AGENTS = list(COLORS)


def moving_avg(x: np.ndarray, w: int = 10) -> np.ndarray:
    c = np.cumsum(np.insert(x.astype(float), 0, 0))
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def trials_to_criterion(correct: np.ndarray, crit: float = 0.8, w: int = 10, start: int = 0) -> float:
    """``start``tan sonra w-pencereli başarı oranının ilk kez crit'e ulaştığı deneme sayısı."""
    x = correct[start:]
    if len(x) < w:
        return np.nan
    ma = np.convolve(x.astype(float), np.ones(w) / w, mode="valid")
    hit = np.flatnonzero(ma >= crit)
    return float(hit[0] + w) if len(hit) else np.nan


def mean_sd(a) -> str:
    a = np.asarray(a, float)
    ok = a[~np.isnan(a)]
    if not len(ok):
        return "—"
    s = f"{ok.mean():.1f} ± {ok.std():.1f}"
    return s + (f" ({len(ok)}/{len(a)})" if len(ok) < len(a) else "")


def plot_curves(curves: dict[str, np.ndarray], title: str, fname: str, vline=None, w=10):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, C in curves.items():
        M = np.array([moving_avg(c, w) for c in C])
        m, s = M.mean(0), M.std(0)
        x = np.arange(1, len(m) + 1)
        ax.plot(x, m, label=name, color=COLORS[name])
        ax.fill_between(x, m - s, m + s, color=COLORS[name], alpha=0.15)
    ax.axhline(0.5, ls=":", c="gray", lw=1)
    ax.axhline(0.8, ls="--", c="gray", lw=1)
    if vline:
        ax.axvline(vline, c="k", lw=1)
        ax.text(vline + 2, 0.05, "ödül yer değiştirdi", fontsize=8)
    ax.set(xlabel="Deneme", ylabel=f"Doğru kol oranı ({w}-deneme kayan ort.)", ylim=(0, 1.02), title=title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / fname, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Deneyler
# ---------------------------------------------------------------------------

def exp_basic(S: Setup, seeds, n_trials=200):
    curves = {n: np.array([S.run(n, s, n_trials)["correct"] for s in seeds]) for n in AGENTS}
    plot_curves(curves, f"Temel öğrenme: {S.pair[0]} (ödül) vs {S.pair[1]}", "1_basic_learning.png")
    rows = []
    for n, C in curves.items():
        ttc = [trials_to_criterion(c) for c in C]
        rows.append({"deney": "temel", "ajan": n, "koşul": "",
                     "%80'e deneme": mean_sd(ttc),
                     "son 50 başarı": mean_sd(C[:, -50:].mean(1) * 100)})
    return rows


def exp_discrimination(S: Setup, seeds, n_trials=200):
    """Koku B, A'ya doğru kademeli karıştırılır: B' = (1-m)·B + m·A."""
    A, B = S.pair
    ms = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95]
    rows, acc = [], {n: [] for n in AGENTS}
    corrs = []
    for m in ms:
        morph = (1 - m) * S.odor_table[B].fillna(0) + m * S.odor_table[A].fillna(0)
        corr = float(np.corrcoef(S.odor_table[A].fillna(0), morph)[0, 1])
        corrs.append(corr)
        odors = dict(S.odors, **{"B'": dp.glomerular_to_pn(morph, S.con)})
        for n in AGENTS:
            fin = [S.run(n, s, n_trials, odors=odors, pair=(A, "B'"))["correct"][-50:].mean() for s in seeds]
            acc[n].append(fin)
            rows.append({"deney": "ayırt etme", "ajan": n, "koşul": f"m={m:.2f} (r={corr:.3f})",
                         "son 50 başarı": mean_sd(np.array(fin) * 100)})
    # Verideki en benzer gerçek koku çifti
    a, b, r = dp.most_similar_pair(S.odor_table)
    for n in AGENTS:
        fin = [S.run(n, s, n_trials, pair=(a, b))["correct"][-50:].mean() for s in seeds]
        rows.append({"deney": "ayırt etme", "ajan": n, "koşul": f"en benzer çift: {a} / {b} (r={r:.3f})",
                     "son 50 başarı": mean_sd(np.array(fin) * 100)})

    fig, ax = plt.subplots(figsize=(6, 4))
    for n in AGENTS:
        a_ = np.array(acc[n])
        ax.errorbar(corrs, a_.mean(1), yerr=a_.std(1), marker="o", capsize=3, label=n, color=COLORS[n])
    ax.axhline(0.5, ls=":", c="gray")
    ax.set(xlabel="Koku profili korelasyonu (A, B')", ylabel="Son 50 denemede başarı",
           title="Benzer kokuları ayırt etme", ylim=(0.3, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "2_discrimination.png", dpi=150)
    plt.close(fig)
    return rows


def exp_reversal(S: Setup, seeds, n_trials=300, switch=150):
    curves = {n: np.array([S.run(n, s, n_trials, reversal_at=switch)["correct"] for s in seeds]) for n in AGENTS}
    plot_curves(curves, "Yeniden öğrenme (reversal)", "3_reversal.png", vline=switch)
    rows = []
    for n, C in curves.items():
        ttc = [trials_to_criterion(c, start=switch) for c in C]
        rows.append({"deney": "reversal", "ajan": n, "koşul": f"{switch}. denemede ters çevirme",
                     "%80'e deneme": mean_sd(ttc),
                     "son 50 başarı": mean_sd(C[:, -50:].mean(1) * 100)})
    return rows


def exp_noise(S: Setup, seeds, n_trials=200):
    levels = [0.0, 0.1, 0.2, 0.4, 0.6, 1.0]
    acc, rows = {n: [] for n in AGENTS}, []
    for nz in levels:
        for n in AGENTS:
            fin = [S.run(n, s, n_trials, noise=nz)["correct"][-50:].mean() for s in seeds]
            acc[n].append(fin)
            rows.append({"deney": "gürültü", "ajan": n, "koşul": f"σ={nz}",
                         "son 50 başarı": mean_sd(np.array(fin) * 100)})
    fig, ax = plt.subplots(figsize=(6, 4))
    for n in AGENTS:
        a_ = np.array(acc[n])
        ax.errorbar(levels, a_.mean(1), yerr=a_.std(1), marker="o", capsize=3, label=n, color=COLORS[n])
    ax.axhline(0.5, ls=":", c="gray")
    ax.set(xlabel="Girdi gürültüsü σ (en yüksek tepkiye oranla)", ylabel="Son 50 denemede başarı",
           title="Gürültü dayanıklılığı", ylim=(0.3, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "5_noise.png", dpi=150)
    plt.close(fig)
    return rows


def exp_delay(S: Setup, seeds, n_trials=200):
    lens = [1, 2, 4, 8, 12]
    lambdas = [0.5, 0.8, 0.95]
    rows = []
    res: dict[str, list] = {}
    configs = [(f"MB λ={lam}", "MB (connectome)", {"trace_decay": lam}) for lam in lambdas]
    configs.append(("Q-learning", "Q-learning", {}))
    for label, n, kw in configs:
        res[label] = []
        for L in lens:
            C = np.array([S.run(n, s, n_trials, arm_len=L, agent_kw=kw)["correct"] for s in seeds])
            res[label].append(C[:, -50:].mean(1))
            rows.append({"deney": "gecikmeli ödül", "ajan": label, "koşul": f"kol uzunluğu={L}",
                         "%80'e deneme": mean_sd([trials_to_criterion(c) for c in C]),
                         "son 50 başarı": mean_sd(C[:, -50:].mean(1) * 100)})
    fig, ax = plt.subplots(figsize=(6, 4))
    blues = plt.cm.Blues(np.linspace(0.45, 0.95, len(lambdas)))
    for i, (label, *_ ) in enumerate(configs):
        a_ = np.array(res[label])
        c = COLORS["Q-learning"] if label == "Q-learning" else blues[i]
        ax.errorbar(lens, a_.mean(1), yerr=a_.std(1), marker="o", capsize=3, label=label, color=c)
    ax.axhline(0.5, ls=":", c="gray")
    ax.set(xlabel="Kol uzunluğu (seçim ile ödül arasındaki adım)", ylabel="Son 50 denemede başarı",
           title="Gecikmeli ödül ve uygunluk izi", ylim=(0.3, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "4_delay.png", dpi=150)
    plt.close(fig)
    return rows


def exp_visuals(S: Setup, seed=0, n_trials=60):
    """Labirent yolu, valans gelişimi ve KC kod örtüşmesi."""
    # 1) Labirentte izlenen yollar: ilk 10 vs son 10 deneme
    out = S.run("MB (connectome)", seed, n_trials, keep_paths=True)
    N, M = 3, 3

    def xy(loc):
        if loc[0] == "corridor":
            return 0, loc[1]
        if loc[0] == "junction":
            return 0, N
        return (-1 if loc[1] == "L" else 1) * loc[2], N

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, sl, title in [(axes[0], slice(0, 10), "İlk 10 deneme"),
                          (axes[1], slice(n_trials - 10, n_trials), "Son 10 deneme")]:
        ax.plot([0, 0], [0, N], c="lightgray", lw=14, solid_capstyle="round", zorder=0)
        ax.plot([-M, M], [N, N], c="lightgray", lw=14, solid_capstyle="round", zorder=0)
        for res in out["paths"][sl]:
            p = np.array([xy(l) for l in res["path"]], float) + rng.normal(0, 0.06, 2)
            ax.plot(p[:, 0], p[:, 1], c="tab:green" if res["correct"] else "tab:red", alpha=0.7)
        ax.text(-M, N + 0.45, "sol kol", ha="center", fontsize=8)
        ax.text(M, N + 0.45, "sağ kol", ha="center", fontsize=8)
        ax.text(0, -0.5, "başlangıç", ha="center", fontsize=8)
        acc = np.mean([r["correct"] for r in out["paths"][sl]])
        ax.set_title(f"{title} — başarı %{acc*100:.0f}")
        ax.set_xlim(-M - 0.7, M + 0.7)
        ax.set_ylim(-0.9, N + 0.9)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("MB (connectome) ajanının yolları (yeşil: ödüllü koku kolu, kırmızı: cezalı)", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "6_paths.png", dpi=150)
    plt.close(fig)

    # 2) Valans gelişimi
    env = TMazeEnv(S.odors, S.pair, S.pair[0], seed=seed)
    ag = S.agent("MB (connectome)", seed)
    V = []
    for _ in range(n_trials):
        V.append([ag.valence(S.odors[o]) for o in S.pair])
        run_episode(env, ag)
    V = np.array(V)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(V[:, 0], label=f"{S.pair[0]} (ödüllü)")
    ax.plot(V[:, 1], label=f"{S.pair[1]} (cezalı)")
    ax.axhline(0, c="gray", lw=1)
    ax.set(xlabel="Deneme", ylabel="Valans = MBON_yaklaş − MBON_kaç", title="Öğrenilen koku değeri")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "7_valence.png", dpi=150)
    plt.close(fig)

    # 3) KC kodu örtüşmesi: connectome vs rastgele
    classic = ["ethyl acetate", "isoamyl acetate", "benzaldehyde", "1-hexanol", "pentyl acetate",
               "2-heptanone", "acetic acid", "propanoic acid", "ethanol", "methyl salicylate",
               "geranyl acetate", "linalool"]
    names = list(S.pair) + [n for n in classic if n in S.odors and n not in S.pair]
    if len(names) < 6:  # sentetik veri: hepsini kullan
        names = list(S.odors)[:14]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, con, title in [(axes[0], S.con, "Connectome"),
                           (axes[1], dp.shuffled_connectome(S.con, 0), "Rastgele bağlantı")]:
        mb = MushroomBodyAgent(con)
        K = np.array([mb.kc_response(S.odors[n]) > 0 for n in names], float)
        O = K @ K.T / mb.k
        im = ax.imshow(O, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
        ax.set_yticks(range(len(names)), names, fontsize=6)
        off = O[~np.eye(len(names), dtype=bool)]
        ax.set_title(f"{title}: ort. örtüşme {off.mean():.2f}", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Ortak aktif KC oranı")
    fig.savefig(RESULTS / "8_kc_overlap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return []


def exp_kc_code(S: Setup, seeds, n_nulls=20, min_glomeruli=20):
    """Ana soru, temsil düzeyinde: gerçek connectome benzer kokuları KC kodunda
    rastgele ağlardan daha iyi ayırıyor mu? Tüm DoOR koku çiftleri üzerinden."""
    good = S.odor_table.columns[S.odor_table.notna().sum() >= min_glomeruli]
    P = np.array([dp.glomerular_to_pn(S.odor_table[c], S.con) for c in good])
    R = np.corrcoef(S.odor_table[good].fillna(0).T.values)
    iu = np.triu_indices(len(good), 1)
    r = R[iu]

    def overlap(con):
        mb = MushroomBodyAgent(con)
        K = np.array([mb.kc_response(p) > 0 for p in P], float)
        return (K @ K.T / mb.k)[iu]

    real = overlap(S.con)
    nulls = {"MB (rastgele)": np.array([overlap(dp.shuffled_connectome(S.con, s)) for s in range(n_nulls)]),
             "MB (derece-korumalı)": np.array([overlap(dp.degree_preserving_shuffle(S.con, s))
                                               for s in range(n_nulls)])}
    bins = [(-1, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 1.01)]
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(bins))
    width = 0.27
    ax.bar(x - width, [real[(r >= lo) & (r < hi)].mean() for lo, hi in bins], width,
           label="MB (connectome)", color=COLORS["MB (connectome)"])
    for k, (name, N) in enumerate(nulls.items()):
        means, sds = [], []
        for lo, hi in bins:
            m = (r >= lo) & (r < hi)
            b = N[:, m].mean(1)
            a = real[m].mean()
            means.append(b.mean()); sds.append(b.std())
            rows.append({"deney": "KC kodu örtüşmesi", "ajan": name,
                         "koşul": f"koku r∈[{max(lo, -1)}, {min(hi, 1)}) n={m.sum()}",
                         "son 50 başarı": "",
                         "%80'e deneme": "",
                         "connectome örtüşme": f"{a:.3f}",
                         "kontrol örtüşme": f"{b.mean():.3f} ± {b.std():.3f}",
                         "z": f"{(a - b.mean()) / b.std():+.1f}",
                         "connectome'dan kötü ağ": f"{(b > a).sum()}/{n_nulls}"})
        ax.bar(x + k * width, means, width, yerr=sds, capsize=3, label=name, color=COLORS[name])
    ax.set_xticks(x, ["r<0.5", "0.5–0.8", "0.8–0.9", "≥0.9"])
    ax.set(xlabel=f"DoOR koku çifti korelasyonu ({len(good)} koku, {len(r)} çift)",
           ylabel="Ortak aktif KC oranı (düşük = iyi ayırt etme)",
           title="KC kodunda koku ayırt etme: connectome vs kontroller")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "9_kc_code_vs_nulls.png", dpi=150)
    plt.close(fig)
    return rows


EXPERIMENTS = {"basic": exp_basic, "discrimination": exp_discrimination, "reversal": exp_reversal,
               "noise": exp_noise, "delay": exp_delay, "visuals": exp_visuals,
               "kc_code": exp_kc_code}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS))
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    S = Setup()
    print(f"Connectome: {S.con.source} ({S.con.n_pn} PN, {S.con.n_kc} KC) | kokular: {S.pair}")
    seeds = list(range(args.seeds))
    rows = []
    for name in args.only or EXPERIMENTS:
        t0 = time.time()
        fn = EXPERIMENTS[name]
        rows += fn(S, seed=0) if name == "visuals" else fn(S, seeds)
        print(f"  {name:15s} {time.time() - t0:6.1f} sn")
    if rows:
        df = pd.DataFrame(rows).fillna("")
        df.to_csv(RESULTS / "summary.csv", index=False)
        md = df.to_markdown(index=False) if _has_tabulate() else df.to_string(index=False)
        (RESULTS / "summary.md").write_text(
            f"# Sonuç özeti\n\nConnectome: `{S.con.source}` — Kokular: {S.pair[0]} (ödül) / {S.pair[1]}"
            f" — Tohum sayısı: {len(seeds)}\n\n{md}\n", encoding="utf-8")
        print(df.to_string(index=False))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
