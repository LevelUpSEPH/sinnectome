"""T-labirent animasyonu: MB (connectome) ve Q-learning yan yana öğrenir, ortada reversal.

    .venv\\Scripts\\python -m src.animate            # results/tmaze_demo.gif
    .venv\\Scripts\\python -m src.animate --seed 3 --trials 100
"""
from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .experiments import COLORS, RESULTS, Setup, moving_avg
from .tmaze_env import TMazeEnv, run_episode

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

N, M = 3, 3                       # koridor ve kol uzunluğu
SHORT = {"3-octanol": "OCT", "4-methylcyclohexanol": "MCH"}
ODOR_COLORS = ("#e6a23c", "#7b61c9")   # pair[0], pair[1]
AGENTS = ("MB (connectome)", "Q-learning")


def xy(loc):
    if loc[0] == "corridor":
        return 0.0, float(loc[1])
    if loc[0] == "junction":
        return 0.0, float(N)
    return (-1.0 if loc[1] == "L" else 1.0) * loc[2], float(N)


def simulate(S: Setup, seed: int, n_trials: int, switch: int):
    """Her ajan için deneme kayıtları ve MB valans geçmişi."""
    log = {}
    valence = []
    for name in AGENTS:
        env = TMazeEnv(S.odors, S.pair, S.pair[0], corridor_len=N, arm_len=M,
                       max_steps=N + M + 30, seed=seed)
        ag = S.agent(name, seed)
        trials = []
        for t in range(n_trials):
            if t == switch:
                env.reward_odor = S.pair[1]
            if name.startswith("MB"):
                valence.append([ag.valence(S.odors[o]) for o in S.pair])
            res = run_episode(env, ag)
            res["reward_odor"] = env.reward_odor
            trials.append(res)
        log[name] = trials
    return log, np.array(valence)


def build_frames(log, n_trials: int, switch: int, detail: int = 5, max_sub: int = 10):
    """(deneme, MB adım indeksi, Q adım indeksi) listesi.

    İlk `detail` deneme ve reversal sonrası ilk `detail` deneme adım adım,
    kalanlar yalnızca son konumla (hızlandırılmış) gösterilir.
    """
    frames = []
    for t in range(n_trials):
        lens = [len(log[a][t]["path"]) for a in AGENTS]
        slow = t < detail or switch <= t < switch + detail
        if slow:
            n = min(max(lens), max_sub + 1)
            for k in np.linspace(0, 1, n):
                frames.append((t, *[int(round(k * (L - 1))) for L in lens], k >= 1))
            frames.extend([(t, lens[0] - 1, lens[1] - 1, True)] * 3)   # sonucu göster
        else:
            frames.append((t, lens[0] - 1, lens[1] - 1, True))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)   # 10 tohumun ortalamasına en yakın
    ap.add_argument("--trials", type=int, default=80)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--out", default=str(RESULTS / "tmaze_demo.gif"))
    args = ap.parse_args()
    switch = args.trials // 2

    S = Setup()
    log, V = simulate(S, args.seed, args.trials, switch)
    frames = build_frames(log, args.trials, switch)
    acc = {a: moving_avg(np.array([r["correct"] for r in log[a]], float), 10) for a in AGENTS}
    names = [SHORT.get(o, o) for o in S.pair]
    ocol = dict(zip(S.pair, ODOR_COLORS))

    fig = plt.figure(figsize=(11, 6))
    fig.subplots_adjust(left=0.02, right=0.97, top=0.88, bottom=0.08)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], hspace=0.35, wspace=0.18)
    maze_ax = [fig.add_subplot(gs[i, 0]) for i in range(2)]
    curve_ax = fig.add_subplot(gs[0, 1])
    val_ax = fig.add_subplot(gs[1, 1])

    # -- labirentler -------------------------------------------------------
    arms, flies, trails, outcome, labels = {}, {}, {}, {}, {}
    for ax, name in zip(maze_ax, AGENTS):
        ax.plot([0, 0], [0, N], c="#d9d9d9", lw=16, solid_capstyle="round", zorder=0)
        arms[name] = {s: ax.plot([0, sgn * M], [N, N], lw=16, solid_capstyle="round", zorder=1,
                                 alpha=0.55)[0] for s, sgn in (("L", -1), ("R", 1))}
        labels[name] = {s: ax.text(sgn * (M + 1.5), N, "", ha="center", va="center", fontsize=10,
                                   weight="bold") for s, sgn in (("L", -1), ("R", 1))}
        trails[name], = ax.plot([], [], c=COLORS[name], lw=2, alpha=0.6, zorder=2)
        flies[name], = ax.plot([], [], "o", ms=13, c=COLORS[name], mec="black", zorder=3)
        outcome[name] = ax.text(1.6, 0.6, "", ha="left", fontsize=10, weight="bold")
        ax.text(0, -0.45, "başlangıç", ha="center", fontsize=7, c="gray")
        ax.set_title(name, fontsize=11, c=COLORS[name], weight="bold")
        ax.set_xlim(-M - 2.3, M + 2.3)
        ax.set_ylim(-0.8, N + 0.8)
        ax.set_aspect("equal")
        ax.axis("off")

    # -- öğrenme eğrisi ----------------------------------------------------
    x = np.arange(args.trials)
    lines = {a: curve_ax.plot([], [], c=COLORS[a], lw=2, label=a)[0] for a in AGENTS}
    curve_ax.axvline(switch, c="gray", ls="--", lw=1)
    curve_ax.text(switch + 1, 0.04, "reversal", fontsize=8, c="gray")
    curve_ax.axhline(0.5, c="lightgray", lw=1)
    curve_ax.set(xlim=(0, args.trials), ylim=(0, 1.02), ylabel="Doğru seçim (10 den. ort.)")
    curve_ax.legend(loc="lower right", fontsize=8)
    marker = curve_ax.axvline(0, c="black", lw=0.8, alpha=0.4)

    # -- MB valansı --------------------------------------------------------
    bars = val_ax.bar(names, [0, 0], color=ODOR_COLORS)
    lim = max(0.5, float(np.abs(V).max()) * 1.1)
    val_ax.set(ylim=(-lim, lim), ylabel="MB valansı\n(yaklaş − kaç)")
    val_ax.axhline(0, c="gray", lw=1)
    val_txt = val_ax.text(0.5, 0.92, "", transform=val_ax.transAxes, ha="center", fontsize=9)

    title = fig.suptitle("", fontsize=12)

    def draw(f):
        t, i_mb, i_q, finished = f
        rew = log[AGENTS[0]][t]["reward_odor"]
        phase = "öğrenme" if t < switch else "reversal sonrası"
        title.set_text(f"Deneme {t + 1}/{args.trials} — ödüllü koku: {SHORT.get(rew, rew)}  ({phase})")
        for name, idx in zip(AGENTS, (i_mb, i_q)):
            res = log[name][t]
            sides = {"L": res["left_odor"],
                     "R": S.pair[1] if res["left_odor"] == S.pair[0] else S.pair[0]}
            for s, od in sides.items():
                arms[name][s].set_color(ocol[od])
                labels[name][s].set_text(SHORT.get(od, od) + (" ★" if od == rew else ""))
                labels[name][s].set_color(ocol[od])
            p = np.array([xy(l) for l in res["path"][: idx + 1]])
            trails[name].set_data(p[:, 0], p[:, 1])
            flies[name].set_data([p[-1, 0]], [p[-1, 1]])
            if finished:
                if res["reward"] > 0:
                    outcome[name].set_text("ödül +1"); outcome[name].set_color("tab:green")
                elif res["reward"] < 0:
                    outcome[name].set_text("ceza −1"); outcome[name].set_color("tab:red")
                else:
                    outcome[name].set_text("süre doldu"); outcome[name].set_color("gray")
            else:
                outcome[name].set_text("")
        for a in AGENTS:
            lines[a].set_data(x[: t + 1], acc[a][: t + 1])
        marker.set_xdata([t, t])
        for b, v in zip(bars, V[t]):
            b.set_height(v)
        val_txt.set_text(f"MB'nin '{names[0]}' / '{names[1]}' için öğrendiği değer")
        return []

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / args.fps, blit=False)
    anim.save(args.out, writer=PillowWriter(fps=args.fps), dpi=80)
    plt.close(fig)
    for a in AGENTS:
        c = np.array([r["correct"] for r in log[a]])
        print(f"{a}: ilk yarı %{c[:switch].mean()*100:.0f}, son 10 öncesi %{c[switch-10:switch].mean()*100:.0f}, "
              f"son 10 %{c[-10:].mean()*100:.0f}")
    print(f"{len(frames)} kare, {len(frames)/args.fps:.0f} sn → {args.out}")


if __name__ == "__main__":
    main()
