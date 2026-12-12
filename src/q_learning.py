"""Tablo tabanlı Q-learning ajanı (karşılaştırma).

Durum anahtarı = (konum, algılanan kokuların ayrıklaştırılmış hali). Kokular PN
vektörünün eşiklenmesiyle bit dizisine çevrilir; böylece Q-learning de mantar
cisimciği ile *aynı ham girdiyi* görür. Gürültüsüz ortamda her koku tek bir
anahtar üretir; gürültü arttıkça anahtar sayısı patlar (genelleme yoktur).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .tmaze_env import ACTIONS, Observation


class QLearningAgent:
    def __init__(self, alpha: float = 0.2, gamma: float = 0.95, epsilon: float = 0.1,
                 threshold: float = 0.3, seed: int | None = None):
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.threshold = threshold      # en yüksek tepkiye göre ikili eşik
        self.rng = np.random.default_rng(seed)
        self.Q: dict = defaultdict(lambda: np.zeros(len(ACTIONS)))

    def _bits(self, v: np.ndarray | None):
        if v is None:
            return None
        m = float(np.max(v)) or 1.0
        return np.packbits(v / m > self.threshold).tobytes()

    def key(self, obs: Observation):
        return (obs.location, self._bits(obs.odor_left), self._bits(obs.odor_right),
                self._bits(obs.odor_here))

    def begin_episode(self):
        pass

    def act(self, obs: Observation) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        q = self.Q[self.key(obs)]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def learn(self, obs, a, r, nxt, done):
        k = self.key(obs)
        target = r if done else r + self.gamma * self.Q[self.key(nxt)].max()
        self.Q[k][a] += self.alpha * (target - self.Q[k][a])

    @property
    def n_states(self) -> int:
        return len(self.Q)
