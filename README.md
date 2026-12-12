# Kurulum ve Teknik Yapı

Bu belge yalnızca projenin nasıl kurulup çalıştırıldığını ve kodun nasıl düzenlendiğini anlatır.

## Gereksinimler

- Python 3.12 (3.10+ çalışması beklenir)
- Windows, macOS veya Linux
- Ağ erişimi yalnızca ham veriyi yeniden indirmek için gerekir; işlenmiş veri depoda hazırdır.

## Kurulum

```powershell
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Hızlı başlangıç

```powershell
python -m pytest                       # birim testleri (sentetik veriyle, ~saniyeler)
python -m src.experiments --seeds 3    # tüm deneyler, hızlı sürüm
python -m src.experiments              # tüm deneyler, 10 tohum (raporlanan sonuçlar)
python -m src.animate                  # results/tmaze_demo.gif
```

Belirli deneyler için `--only` kullanılır:

```powershell
python -m src.experiments --only basic reversal noise
```

Geçerli adlar: `basic`, `discrimination`, `reversal`, `noise`, `delay`, `visuals`, `kc_code`.

## Dizin yapısı

```
├── src/
│   ├── data_prep.py       # veri indirme/dönüştürme, bağlantı matrisi, kontrol ağları
│   ├── mushroom_body.py   # connectome tabanlı ajan
│   ├── q_learning.py      # tablo tabanlı Q-learning ajanı
│   ├── tmaze_env.py       # T-labirent ortamı (Gym benzeri arayüz)
│   ├── experiments.py     # tüm deneyler, grafikler, özet tablo
│   └── animate.py         # T-labirent animasyonu (GIF)
├── tests/test_core.py     # pytest testleri
├── data/
│   ├── raw/               # ham veri (neuPrint, DoOR)
│   └── processed/         # pn_kc.npz, odors.csv
├── notebooks/analysis.ipynb
├── results/               # grafikler, summary.csv / summary.md, run_log.txt
└── fetch_hemibrain.py     # neuPrint'ten bağlantı verisini indirme
```

## Veri hattı

`src/data_prep.py` iki çıktı üretir (`data/processed/`):

| Dosya | İçerik |
|---|---|
| `pn_kc.npz` | `W`: (1751 × 111) bağlantı ağırlığı matrisi (sinaps sayıları), girdi etiketleri, kaynak adı |
| `odors.csv` | 46 satır (glomerül) × 630 sütun (koku); çalışma anında `glomerular_to_pn` ile 111 boyutlu girdi vektörüne açılır |

İşlenmiş dosyalar depoda bulunduğu için deneyler doğrudan çalışır. Yeniden üretmek için:

```powershell
python -m src.data_prep --source auto        # önbellek varsa neuprint, yoksa sentetik
python -m src.data_prep --source neuprint    # data/raw/neuprint_pn_kc.csv önbelleğinden
python -m src.data_prep --source synthetic   # ağ erişimi gerektirmez
python -m src.data_prep --source flywire     # data/raw/ altına indirilmiş FlyWire dosyalarıyla
```

**Bağlantı verisini sıfırdan indirmek** (neuPrint hesabı ve token gerekir):

```powershell
python fetch_hemibrain.py
```

Token gizli olarak sorulur ve kaydedilmez; alternatif olarak `NEUPRINT_TOKEN` ortam değişkeni kullanılabilir. Sonuç `data/raw/neuprint_pn_kc.csv` olarak önbelleğe alınır, sonraki çalıştırmalarda token gerekmez. 3'ten az sinapslı bağlantılar atılır (`min_weight=3`).

**Koku verisi**: `data/raw/door_response_matrix.csv` varsa o kullanılır; yoksa `.RData` dosyası `rdata` paketiyle okunur; ikisi de yoksa sentetik koku profilleri üretilir.

## Model

`MushroomBodyAgent` (`src/mushroom_body.py`) üç katmanlı bir ağdır:

```
girdi (111) ──W, sabit──▶ kod katmanı (1751, k-WTA) ──w_app / w_av, öğrenilir──▶ 2 çıkış
```

| Adım | Uygulama |
|---|---|
| Kodlama | `drive = W @ x`; en yüksek `k = round(sparsity · 1751)` birim açık, değer `1/k` (toplam 1) |
| Değer | `V = w_app·kc − w_av·kc` |
| Seçim | `P(sol) = σ(β · (V_sol − V_sağ))`, yalnızca yol ayrımında; koridorda her zaman "ileri" |
| Öğrenme | Ödül: `w_av -= lr · r · trace · k`; ceza: `w_app -= lr · |r| · trace · k`; ağırlıklar ≥ 0 |
| Uygunluk izi | Seçim anındaki kod `trace`'e yazılır, her adımda `trace_decay` ile söner |
| Geri dönüş | Her bölüm başında ağırlıklar `recovery` oranında `w0`'a çekilir |

Varsayılan hiperparametreler: `sparsity=0.05`, `lr=0.1`, `beta=5.0`, `trace_decay=0.8`, `recovery=0.01`, `w0=1.0`.

**Kontrol ağları** (`data_prep.py`):

- `shuffled_connectome`: her kod biriminin girdi sayısı ve ağırlık değerleri korunur, hangi girdilere bağlandığı karıştırılır.
- `degree_preserving_shuffle`: buna ek olarak her girdi biriminin çıkış derecesi ve toplam ağırlık korunur.

## Karşılaştırma ajanı

`QLearningAgent` (`src/q_learning.py`): durum anahtarı = (konum, eşiklenmiş girdi vektörlerinin bit dizisi). Girdi vektörü en yüksek değerine bölünür ve `threshold=0.3` ile ikili hale getirilir. Varsayılanlar: `alpha=0.2`, `gamma=0.95`, `epsilon=0.1`.

## Ortam

`TMazeEnv` (`src/tmaze_env.py`), Gym benzeri `reset()` / `step(action)` arayüzü:

- Konumlar: koridor (`corridor_len=3`), yol ayrımı, iki kol (`arm_len=3`)
- Eylemler: `0=ileri`, `1=sol`, `2=sağ`; geçersiz eylem yerinde kalır ve bir adım harcar
- Gözlem: yol ayrımında iki kolun girdi vektörü, kol içinde o kolun vektörü
- Koku→kol eşleşmesi her bölümde rastgele
- Ödül yalnızca kol sonunda: `+1` / `−1`; `max_steps=40`
- `noise`: girdiye en yüksek değere oranla Gauss gürültüsü

`run_episode(env, agent)` bir bölüm çalıştırır; ajanlar `begin_episode()`, `act(obs)`, `learn(obs, a, r, next_obs, done)` arayüzünü uygular.

## Deneyler ve çıktılar

`python -m src.experiments` şunları `results/` altına yazar:

| Deney | Çıktı |
|---|---|
| `basic` | `1_basic_learning.png` |
| `discrimination` | `2_discrimination.png` |
| `reversal` | `3_reversal.png` |
| `delay` | `4_delay.png` |
| `noise` | `5_noise.png` |
| `visuals` | `6_paths.png`, `7_valence.png`, `8_kc_overlap.png` |
| `kc_code` | `9_kc_code_vs_nulls.png` |
| tümü | `summary.csv`, `summary.md` |

Her deney `--seeds` adet tohumla tekrarlanır (varsayılan 10); ortam ve ajan RNG'leri ayrı tohumlanır, kontrol ağları her tohumda yeniden üretilir. 10 tohumla tam çalıştırma yaklaşık 45 saniye sürer (`results/run_log.txt`).

## Testler

```powershell
python -m pytest
```

`tests/test_core.py` sentetik veriyle çalışır ve şunları doğrular: ödülün yalnızca kol sonunda verilmesi, kontrol ağlarının derece korumaları, kodun seyrekliği ve her iki ajanın 150 bölümde öğrenmesi.
