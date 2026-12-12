"""Connectome tabanlı mantar cisimciği (mushroom body) ajanı.

PN → KC   : connectome'daki sinaps sayıları (sabit)
KC        : en aktif %k KC dışındakiler sıfırlanır (APL inhibisyonu), ikili kod
KC → MBON : öğrenilen ağırlıklar, iki MBON: "yaklaş" (app) ve "kaç" (av)
Karar     : P(sol) = sigmoid(β · (V_sol − V_sağ)),  V = app·kc − av·kc
Dopamin   : ödül → aktif KC→"kaç" sinapsları zayıflar
            ceza → aktif KC→"yaklaş" sinapsları zayıflar
Uygunluk izi: seçim anındaki KC kodu e, her adımda λ ile söner; dopamin e'ye uygulanır.

Koridorda ajan doğuştan "ileri" gider (sineğin yürüme refleksi); öğrenme
yalnızca yol ayrımındaki koku seçimi üzerindedir.
"""
from __future__ import annotations

import numpy as np

from .data_prep import Connectome
from .tmaze_env import FORWARD, LEFT, RIGHT, Observation


class MushroomBodyAgent:
    def __init__(self, con: Connectome, sparsity: float = 0.05, lr: float = 0.1,
                 beta: float = 5.0, trace_decay: float = 0.8, recovery: float = 0.01,
                 w0: float = 1.0, seed: int | None = None):
        self.W = con.W
        self.n_kc = con.n_kc
        self.k = max(1, int(round(sparsity * self.n_kc)))
        self.lr, self.beta, self.trace_decay = lr, beta, trace_decay
        self.recovery, self.w0 = recovery, w0
        self.rng = np.random.default_rng(seed)
        self.w_app = np.full(self.n_kc, w0)
        self.w_av = np.full(self.n_kc, w0)
        self.trace = np.zeros(self.n_kc)
        self.last_choice_prob = 0.5

    # -- sinir devresi -----------------------------------------------------
    def kc_response(self, pn: np.ndarray) -> np.ndarray:
        """Seyrek, ikili KC kodu (aktif KC'ler 1/k, toplamı 1)."""
        drive = self.W @ pn
        kc = np.zeros(self.n_kc)
        if drive.max() <= 0:
            return kc
        idx = np.argpartition(drive, -self.k)[-self.k:]
        idx = idx[drive[idx] > 0]
        kc[idx] = 1.0 / len(idx)
        return kc

    def mbon(self, kc: np.ndarray) -> tuple[float, float]:
        return float(self.w_app @ kc), float(self.w_av @ kc)

    def valence(self, pn: np.ndarray) -> float:
        a, v = self.mbon(self.kc_response(pn))
        return a - v

    # -- ajan arayüzü ------------------------------------------------------
    def begin_episode(self):
        self.trace[:] = 0
        # homeostatik geri dönüş: ağırlıklar yavaşça başlangıç değerine döner
        if self.recovery:
            self.w_app += self.recovery * (self.w0 - self.w_app)
            self.w_av += self.recovery * (self.w0 - self.w_av)

    def act(self, obs: Observation) -> int:
        if obs.location[0] != "junction":
            return FORWARD
        kc_l, kc_r = self.kc_response(obs.odor_left), self.kc_response(obs.odor_right)
        vl = np.subtract(*self.mbon(kc_l))
        vr = np.subtract(*self.mbon(kc_r))
        p_left = 1.0 / (1.0 + np.exp(-self.beta * (vl - vr)))
        self.last_choice_prob = p_left
        go_left = self.rng.random() < p_left
        self.trace = (kc_l if go_left else kc_r).copy()   # uygunluk izi
        return LEFT if go_left else RIGHT

    def learn(self, obs, a, r, nxt, done):
        if r > 0:      # ödül dopamini (PAM) → "kaç" MBON sinapsları depresyon
            self.w_av -= self.lr * r * self.trace * self.k
        elif r < 0:    # ceza dopamini (PPL1) → "yaklaş" MBON sinapsları depresyon
            self.w_app -= self.lr * (-r) * self.trace * self.k
        np.clip(self.w_app, 0, None, out=self.w_app)
        np.clip(self.w_av, 0, None, out=self.w_av)
        self.trace *= self.trace_decay
