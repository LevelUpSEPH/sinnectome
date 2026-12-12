"""Koku tabanlı T-labirent ortamı.

        [Sol kol, M adım] ← ─ ┬ ─ → [Sağ kol, M adım]
                              │
                              │  koridor, N adım
                          [Başlangıç]

- Konumlar: ("corridor", i) i=0..N-1, ("junction",), ("arm", "L"/"R", j) j=1..M
- Eylemler: 0=ileri, 1=sol, 2=sağ. Geçersiz eylem (ör. koridorda sola dönmek,
  yol ayrımında ileri gitmek) sineği yerinde bırakır ve bir adım harcar.
- Kokular yalnızca yol ayrımında (iki koldan) ve kolun içinde (o kolun kokusu)
  algılanır. Koku→kol eşleşmesi her denemede rastgeledir.
- Ödül yalnızca kolun sonunda: ödüllü koku +1, diğeri -1, diğer adımlar 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FORWARD, LEFT, RIGHT = 0, 1, 2
ACTIONS = (FORWARD, LEFT, RIGHT)
ACTION_NAMES = ("ileri", "sol", "sağ")


@dataclass
class Observation:
    location: tuple
    odor_left: np.ndarray | None = None    # yol ayrımında sol koldan gelen PN girdisi
    odor_right: np.ndarray | None = None   # yol ayrımında sağ koldan gelen PN girdisi
    odor_here: np.ndarray | None = None    # kol içindeyken algılanan koku


@dataclass
class TMazeEnv:
    odors: dict[str, np.ndarray]           # koku adı -> PN aktivite vektörü
    odor_pair: tuple[str, str]             # labirentte kullanılan iki koku
    reward_odor: str                       # ödüllü koku
    corridor_len: int = 3
    arm_len: int = 3
    noise: float = 0.0                     # girdi gürültüsü (en yüksek tepkiye göre std)
    max_steps: int = 40
    seed: int | None = None
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        assert self.reward_odor in self.odor_pair
        self.rng = np.random.default_rng(self.seed)
        self._scale = max(float(np.max(self.odors[o])) for o in self.odor_pair) or 1.0
        self.location: tuple = ("corridor", 0)
        self.left_odor = self.right_odor = self.odor_pair[0]
        self.t = 0

    # -- yardımcılar -------------------------------------------------------
    def _sense(self, name: str) -> np.ndarray:
        v = self.odors[name]
        if self.noise > 0:
            v = v + self.rng.normal(0, self.noise * self._scale, size=v.shape)
        return np.clip(v, 0, None)

    def _observe(self) -> Observation:
        loc = self.location
        if loc[0] == "junction":
            return Observation(loc, self._sense(self.left_odor), self._sense(self.right_odor))
        if loc[0] == "arm":
            return Observation(loc, odor_here=self._sense(self.arm_odor(loc[1])))
        return Observation(loc)

    def arm_odor(self, side: str) -> str:
        return self.left_odor if side == "L" else self.right_odor

    @property
    def correct_side(self) -> str:
        return "L" if self.left_odor == self.reward_odor else "R"

    # -- Gym benzeri arayüz ------------------------------------------------
    def reset(self) -> Observation:
        a, b = self.odor_pair
        self.left_odor, self.right_odor = (a, b) if self.rng.random() < 0.5 else (b, a)
        self.location = ("corridor", 0) if self.corridor_len > 0 else ("junction",)
        self.t = 0
        return self._observe()

    def step(self, action: int) -> tuple[Observation, float, bool, dict]:
        self.t += 1
        loc, reward, done = self.location, 0.0, False
        kind = loc[0]
        if kind == "corridor" and action == FORWARD:
            i = loc[1] + 1
            self.location = ("corridor", i) if i < self.corridor_len else ("junction",)
        elif kind == "junction" and action in (LEFT, RIGHT):
            self.location = ("arm", "L" if action == LEFT else "R", 1)
        elif kind == "arm" and action == FORWARD:
            self.location = ("arm", loc[1], loc[2] + 1)
        if self.location[0] == "arm" and self.location[2] >= self.arm_len:
            done = True
            reward = 1.0 if self.arm_odor(self.location[1]) == self.reward_odor else -1.0
        if self.t >= self.max_steps:
            done = True
        info = {"correct_side": self.correct_side}
        return self._observe(), reward, done, info


def run_episode(env: TMazeEnv, agent, learn: bool = True) -> dict:
    """Bir deneme çalıştırır. Dönen sözlük: ödül, doğru seçim, adım sayısı, yol."""
    obs = env.reset()
    agent.begin_episode()
    path = [env.location]
    choice, total, done = None, 0.0, False
    while not done:
        a = agent.act(obs)
        if choice is None and obs.location[0] == "junction" and a in (LEFT, RIGHT):
            choice = "L" if a == LEFT else "R"
        nxt, r, done, info = env.step(a)
        if learn:
            agent.learn(obs, a, r, nxt, done)
        total += r
        obs = nxt
        path.append(env.location)
    return {"reward": total, "correct": choice == env.correct_side, "choice": choice,
            "steps": env.t, "path": path, "left_odor": env.left_odor}
