"""Connectome ve koku tepki verisini hazırlama.

Üç veri kaynağı desteklenir:

1. **neuPrint (hemibrain)**: ``NEUPRINT_TOKEN`` ortam değişkeni ile.
   ``python -m src.data_prep --source neuprint``
2. **FlyWire (Zenodo/Codex dışa aktarımı)**: ``data/raw/`` altına indirilmiş
   bağlantı ve sınıflandırma dosyaları ile.
   ``python -m src.data_prep --source flywire``
3. **Sentetik (B planı)**: Connectome istatistiklerine dayalı bağlantılar
   (KC başına ~6-7 PN girdisi, log-normal sinaps sayıları). Ağ erişimi gerekmez.
   ``python -m src.data_prep --source synthetic``

Koku verisi:
- ``data/raw/door_response_matrix.csv`` varsa (satırlar: glomerül/reseptör,
  sütunlar: kokular) DoOR verisi kullanılır.
- Yoksa ``data/raw/door_response_matrix.RData`` ``rdata`` paketi ile okunur.
- İkisi de yoksa sentetik koku profilleri üretilir.

Çıktılar (``data/processed/``):
- ``pn_kc.npz``     : W (n_kc x n_pn) sinaps sayıları, pn_glomeruli, kaynak etiketi
- ``odors.csv``     : satırlar glomerül, sütunlar koku; PN aktivite vektörleri
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Hemibrain'deki uniglomerüler PN'lerin innerve ettiği başlıca glomerüller.
GLOMERULI = [
    "D", "DA1", "DA2", "DA3", "DA4l", "DA4m", "DC1", "DC2", "DC3", "DC4",
    "DL1", "DL2d", "DL2v", "DL3", "DL4", "DL5", "DM1", "DM2", "DM3", "DM4",
    "DM5", "DM6", "DP1l", "DP1m", "V", "VA1d", "VA1v", "VA2", "VA3", "VA4",
    "VA5", "VA6", "VA7l", "VA7m", "VC1", "VC2", "VC3l", "VC3m", "VC4", "VC5",
    "VL1", "VL2a", "VL2p", "VM1", "VM2", "VM3", "VM4", "VM5d", "VM5v", "VM7d",
    "VM7v",
]

# Klasik sinek öğrenme kokuları (DoOR adlandırması).
ODOR_A = "3-octanol"
ODOR_B = "4-methylcyclohexanol"


@dataclass
class Connectome:
    W: np.ndarray               # (n_kc, n_pn) sinaps sayısı
    pn_glomeruli: list[str]     # her PN sütununun glomerülü
    source: str

    @property
    def n_kc(self) -> int:
        return self.W.shape[0]

    @property
    def n_pn(self) -> int:
        return self.W.shape[1]


# ---------------------------------------------------------------------------
# Connectome kaynakları
# ---------------------------------------------------------------------------

def synthetic_connectome(n_kc: int = 2000, seed: int = 0) -> Connectome:
    """Connectome istatistiklerine dayalı PN→KC matrisi (B planı).

    - Glomerül başına 1-5 PN (hemibrain'e benzer dağılım)
    - KC başına ortalama ~6.5 PN girdisi (Caron ve ark. 2013; Li ve ark. 2020)
    - Sinaps sayıları log-normal (ortalama ~5)
    """
    rng = np.random.default_rng(seed)
    pn_glom: list[str] = []
    for g in GLOMERULI:
        pn_glom += [g] * int(rng.integers(1, 4))
    n_pn = len(pn_glom)
    W = np.zeros((n_kc, n_pn))
    for i in range(n_kc):
        k = int(np.clip(rng.poisson(6.5), 2, 12))
        pns = rng.choice(n_pn, size=k, replace=False)
        W[i, pns] = np.maximum(1, np.round(rng.lognormal(np.log(4.5), 0.6, size=k)))
    return Connectome(W, pn_glom, "synthetic")


def _glomerulus_from_type(t: str) -> str | None:
    """'DA1_lPN', 'VM7d_adPN', 'VP1d+_lvPN' -> 'DA1', 'VM7d', ... (çok glomerüllüler hariç)."""
    if not isinstance(t, str) or "+" in t or t.startswith("M_"):
        return None
    m = re.match(r"^([A-Z]{1,2}[A-Za-z0-9]*?)_[a-z0-9]*PN", t)
    return m.group(1) if m else None


def neuprint_connectome(min_weight: int = 3) -> Connectome:
    """hemibrain v1.2.1'den uniglomerüler PN → KC bağlantıları.

    İlk indirmeden sonra ``data/raw/neuprint_pn_kc.csv`` önbelleği kullanılır
    (token gerekmez). Yeniden indirmek için bu dosyayı silin.
    """
    cache = RAW / "neuprint_pn_kc.csv"
    if cache.exists():
        conn = pd.read_csv(cache)
        conn = conn[conn["weight"] >= min_weight]
        return _adjacency_to_connectome(conn, "neuprint:hemibrain:v1.2.1")
    from neuprint import Client, NeuronCriteria as NC, fetch_adjacencies

    token = os.environ.get("NEUPRINT_TOKEN")
    if not token:
        raise RuntimeError("NEUPRINT_TOKEN ortam değişkeni tanımlı değil "
                           "(https://neuprint.janelia.org -> Account -> Auth Token).")
    c = Client("neuprint.janelia.org", dataset="hemibrain:v1.2.1", token=token)
    pn_crit = NC(type=".*_.*PN", regex=True)
    kc_crit = NC(type="KC.*", regex=True)
    neurons, conn = fetch_adjacencies(pn_crit, kc_crit, min_total_weight=min_weight, client=c)
    conn = conn.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()
    types = neurons.set_index("bodyId")["type"]
    conn["glom"] = conn["bodyId_pre"].map(types).map(_glomerulus_from_type)
    conn = conn.dropna(subset=["glom"])
    neurons.to_csv(RAW / "neuprint_neurons.csv", index=False)
    conn.to_csv(RAW / "neuprint_pn_kc.csv", index=False)
    return _adjacency_to_connectome(conn, "neuprint:hemibrain:v1.2.1")


def flywire_connectome(min_weight: int = 3) -> Connectome:
    """FlyWire dışa aktarımından PN → KC.

    Beklenen dosyalar (Codex 'Download' sayfası veya Zenodo 10676866):
    - data/raw/connections*.csv[.gz] veya *.feather : pre_root_id, post_root_id, syn_count
    - data/raw/classification*.csv[.gz]               : root_id, cell_type / hemibrain_type, class
    """
    conn_files = sorted(RAW.glob("*connections*"))
    cls_files = sorted(RAW.glob("*classification*")) + sorted(RAW.glob("*consolidated_cell_types*"))
    if not conn_files or not cls_files:
        raise FileNotFoundError("data/raw/ altında FlyWire bağlantı ve sınıflandırma dosyaları bulunamadı.")
    read = lambda p: pd.read_feather(p) if p.suffix == ".feather" else pd.read_csv(p)
    cls = read(cls_files[0])
    type_col = next(c for c in ["hemibrain_type", "cell_type", "primary_type"] if c in cls.columns)
    id_col = "root_id" if "root_id" in cls.columns else cls.columns[0]
    types = cls.set_index(id_col)[type_col].astype(str)
    kc_ids = set(types[types.str.startswith("KC")].index)
    pn_ids = set(types[types.str.contains(r"_.*PN$", regex=True)].index)
    conn = read(conn_files[0])
    pre = next(c for c in ["pre_root_id", "pre_pt_root_id"] if c in conn.columns)
    post = next(c for c in ["post_root_id", "post_pt_root_id"] if c in conn.columns)
    wcol = next(c for c in ["syn_count", "weight"] if c in conn.columns)
    conn = conn[conn[pre].isin(pn_ids) & conn[post].isin(kc_ids)]
    conn = conn.groupby([pre, post], as_index=False)[wcol].sum()
    conn.columns = ["bodyId_pre", "bodyId_post", "weight"]
    conn = conn[conn["weight"] >= min_weight]
    conn["glom"] = conn["bodyId_pre"].map(types).map(_glomerulus_from_type)
    conn = conn.dropna(subset=["glom"])
    return _adjacency_to_connectome(conn, "flywire")


def _adjacency_to_connectome(conn: pd.DataFrame, source: str) -> Connectome:
    pns = conn.drop_duplicates("bodyId_pre").sort_values(["glom", "bodyId_pre"])
    pn_index = {b: i for i, b in enumerate(pns["bodyId_pre"])}
    kcs = sorted(conn["bodyId_post"].unique())
    kc_index = {b: i for i, b in enumerate(kcs)}
    W = np.zeros((len(kcs), len(pn_index)))
    for pre, post, w in conn[["bodyId_pre", "bodyId_post", "weight"]].itertuples(index=False):
        W[kc_index[post], pn_index[pre]] += w
    return Connectome(W, list(pns["glom"]), source)


def shuffled_connectome(con: Connectome, seed: int = 0) -> Connectome:
    """Rastgele bağlantılı kontrol (Ajan 3).

    Her KC'nin girdi sayısı ve sinaps ağırlıkları korunur; hangi PN'lerden
    girdi aldığı rastgele seçilir. Böylece yalnızca *bağlantı yapısı* bozulur.
    """
    rng = np.random.default_rng(seed)
    W = np.zeros_like(con.W)
    for i, row in enumerate(con.W):
        nz = row[row > 0]
        cols = rng.choice(con.n_pn, size=len(nz), replace=False)
        W[i, cols] = rng.permutation(nz)
    return Connectome(W, con.pn_glomeruli, con.source + "+shuffled")


def degree_preserving_shuffle(con: Connectome, seed: int = 0) -> Connectome:
    """Daha sıkı kontrol: hem KC girdi sayısı hem PN çıktı sayısı korunur.

    Kenarların PN uçları kendi aralarında karıştırılır (configuration model);
    aynı KC'ye aynı PN iki kez düşerse yeni bir karıştırma denenir. Böylece
    glomerüllerin KC'lerde ne kadar temsil edildiği korunur, yalnızca hangi
    PN'lerin aynı KC'de birleştiği rastgeleleşir.
    """
    rng = np.random.default_rng(seed)
    kc, pn = np.nonzero(con.W)
    w = con.W[kc, pn]
    pn_new = pn.copy()
    for _ in range(50):
        rng.shuffle(pn_new)
        key = kc * con.n_pn + pn_new
        _, first, counts = np.unique(key, return_index=True, return_counts=True)
        dup = np.setdiff1d(np.arange(len(key)), first)
        if not len(dup):
            break
        # yalnızca çakışan kenarları başka rastgele kenarlarla takas et
        for i in dup:
            for _ in range(100):
                j = rng.integers(len(key))
                a, b = kc[i] * con.n_pn + pn_new[j], kc[j] * con.n_pn + pn_new[i]
                row_i, row_j = set(pn_new[kc == kc[i]]), set(pn_new[kc == kc[j]])
                if pn_new[j] not in row_i and pn_new[i] not in row_j:
                    pn_new[i], pn_new[j] = pn_new[j], pn_new[i]
                    break
        if len(np.unique(kc * con.n_pn + pn_new)) == len(key):
            break
    W = np.zeros_like(con.W)
    np.add.at(W, (kc, pn_new), w)
    return Connectome(W, con.pn_glomeruli, con.source + "+degree-shuffled")


# ---------------------------------------------------------------------------
# Koku verisi
# ---------------------------------------------------------------------------

def load_door() -> pd.DataFrame | None:
    """DoOR tepki matrisi: satırlar glomerül, sütunlar koku. Yoksa None."""
    csv = RAW / "door_response_matrix.csv"
    rda = RAW / "door_response_matrix.RData"
    if not csv.exists() and (RAW / "door_src_door_response_matrix.csv").exists():
        convert_door_github(csv)
    if csv.exists():
        df = pd.read_csv(csv, index_col=0)
    elif rda.exists():
        import rdata
        obj = rdata.read_rda(str(rda))
        df = next(iter(obj.values()))
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df)
    else:
        return None
    df = _door_to_glomeruli(df)
    return df


DOOR_URL = "https://raw.githubusercontent.com/ropensci/DoOR.data/master/data"


def convert_door_github(out: Path) -> pd.DataFrame:
    """DoOR.data GitHub dosyalarını (``door_src_*.csv``) glomerül × koku adı
    matrisine çevirir.

    Kaynak: ropensci/DoOR.data — ``door_response_matrix.csv`` (InChIKey × reseptör,
    0–1 normalize konsensüs tepkisi), ``door_mappings.csv`` (reseptör → glomerül),
    ``odor.csv`` (InChIKey → ad). Birden fazla glomerüle giden ("DM5+DM3") veya
    eşlemesi belirsiz reseptörler atlanır; aynı glomerüle giden reseptörlerin
    ortalaması alınır. Ölçülmemiş değerler NaN olarak kalır.
    """
    m = pd.read_csv(RAW / "door_src_door_response_matrix.csv", sep=";").drop(index="SFR", errors="ignore")
    mp = pd.read_csv(RAW / "door_src_door_mappings.csv", sep=";")
    od = pd.read_csv(RAW / "door_src_odor.csv", sep=";")
    rec2glom = {r: g for r, g in zip(mp["receptor"], mp["glomerulus"])
                if isinstance(g, str) and g in GLOMERULI}
    m = m.loc[:, [c for c in m.columns if c in rec2glom]]
    glom = m.T.groupby(m.columns.map(rec2glom)).mean()           # glomerül × InChIKey
    names = od.drop_duplicates("InChIKey").set_index("InChIKey")["Name"]
    glom.columns = [names.get(k, k) for k in glom.columns]
    glom = glom.loc[:, ~glom.columns.duplicated()]
    glom = glom.loc[:, glom.notna().any()]
    glom.to_csv(out)
    return glom


def _door_to_glomeruli(df: pd.DataFrame) -> pd.DataFrame:
    """DoOR reseptör/ORN adlarını glomerüle eşler. DoOR matrisinde satırlar kokular
    (InChIKey) ve sütunlar reseptörler olabilir; gerekiyorsa çevrilir."""
    if not any(str(i) in GLOMERULI for i in df.index):
        if any(str(c) in GLOMERULI for c in df.columns):
            df = df.T
        elif (RAW / "door_mappings.csv").exists():
            mp = pd.read_csv(RAW / "door_mappings.csv")  # receptor, glomerulus
            m = dict(zip(mp["receptor"], mp["glomerulus"]))
            if not any(c in m for c in df.index):
                df = df.T
            df = df.rename(index=m)
            df = df[df.index.isin(GLOMERULI)]
            df = df.groupby(level=0).mean()
    return df


def synthetic_odors(seed: int = 1) -> pd.DataFrame:
    """Sentetik glomerüler tepki profilleri (DoOR yoksa).

    Her koku glomerüllerin ~%20'sini güçlü, kalanını zayıf aktive eder. DoOR'daki
    gibi değerler [0, 1] aralığındadır. Ayrıca 'benzer' kokular üretilir
    (OCT'nin yüksek korelasyonlu bir varyantı).
    """
    rng = np.random.default_rng(seed)
    names = [ODOR_A, ODOR_B, "ethyl acetate", "isoamyl acetate", "benzaldehyde",
             "1-hexanol", "pentyl acetate", "2-heptanone"]
    data = {}
    for n in names:
        v = rng.gamma(0.6, 0.12, size=len(GLOMERULI))
        strong = rng.choice(len(GLOMERULI), size=10, replace=False)
        v[strong] += rng.uniform(0.4, 1.0, size=10)
        data[n] = np.clip(v, 0, 1)
    # 3-oktanole kimyasal olarak benzer bir koku (yüksek korelasyonlu profil)
    data["3-octanol-like"] = np.clip(0.85 * data[ODOR_A] + 0.15 * rng.permutation(data[ODOR_A]), 0, 1)
    return pd.DataFrame(data, index=GLOMERULI)


def most_similar_pair(odors: pd.DataFrame, min_coverage: float = 0.6) -> tuple[str, str, float]:
    """Tam profili olan kokular arasında en yüksek korelasyonlu çifti bulur."""
    cov = odors.notna().mean()
    sub = odors.loc[:, cov >= min_coverage].fillna(0)
    sub = sub.loc[:, sub.std() > 0]
    C = np.corrcoef(sub.T.values)
    np.fill_diagonal(C, -np.inf)
    i, j = np.unravel_index(np.argmax(C), C.shape)
    return sub.columns[i], sub.columns[j], float(C[i, j])


def glomerular_to_pn(odor_glom: pd.Series, con: Connectome) -> np.ndarray:
    """Glomerül tepkisini connectome'daki her PN'ye yayar (aynı glomerüldeki
    PN'ler aynı ORN girdisini alır). Eksik glomerüller 0 kabul edilir."""
    v = odor_glom.reindex(con.pn_glomeruli).fillna(0).to_numpy(dtype=float)
    return np.clip(v, 0, None)


# ---------------------------------------------------------------------------
# Kaydet / yükle
# ---------------------------------------------------------------------------

def save(con: Connectome, odors: pd.DataFrame) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED / "pn_kc.npz", W=con.W,
                        pn_glomeruli=np.array(con.pn_glomeruli), source=con.source)
    odors.to_csv(PROCESSED / "odors.csv")


def load(prepare_if_missing: bool = True) -> tuple[Connectome, pd.DataFrame]:
    f = PROCESSED / "pn_kc.npz"
    if not f.exists():
        if not prepare_if_missing:
            raise FileNotFoundError(f)
        prepare("synthetic")
    z = np.load(f, allow_pickle=False)
    con = Connectome(z["W"], [str(g) for g in z["pn_glomeruli"]], str(z["source"]))
    odors = pd.read_csv(PROCESSED / "odors.csv", index_col=0)
    return con, odors


def prepare(source: str = "auto") -> tuple[Connectome, pd.DataFrame]:
    RAW.mkdir(parents=True, exist_ok=True)
    if source == "auto":
        source = ("neuprint" if os.environ.get("NEUPRINT_TOKEN") or (RAW / "neuprint_pn_kc.csv").exists()
                  else "synthetic")
    con = {"neuprint": neuprint_connectome,
           "flywire": flywire_connectome,
           "synthetic": synthetic_connectome}[source]()
    odors = load_door()
    odor_src = "DoOR"
    if odors is None:
        odors, odor_src = synthetic_odors(), "synthetic"
    save(con, odors)
    nnz = (con.W > 0).sum(1)
    print(f"Connectome: {con.source} | {con.n_pn} PN, {con.n_kc} KC, "
          f"KC başına ortalama {nnz.mean():.2f} PN girdisi")
    print(f"Koku verisi: {odor_src} | {odors.shape[1]} koku, {odors.shape[0]} glomerül")
    for o in (ODOR_A, ODOR_B):
        print(f"  {o}: {'var' if o in odors.columns else 'YOK'}")
    return con, odors


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["auto", "neuprint", "flywire", "synthetic"], default="auto")
    prepare(ap.parse_args().source)
