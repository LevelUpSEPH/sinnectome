r"""hemibrain (neuPrint) PN -> KC bağlantılarını indirir.

Token gizli olarak sorulur (ekranda görünmez), yalnızca bu işlem için kullanılır
ve hiçbir yere kaydedilmez. Veri data/raw/neuprint_pn_kc.csv olarak önbelleğe
alınır; sonraki çalıştırmalarda token gerekmez.

    .venv\Scripts\python.exe fetch_hemibrain.py
"""
import getpass
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
if not os.environ.get("NEUPRINT_TOKEN"):
    os.environ["NEUPRINT_TOKEN"] = getpass.getpass("neuPrint Auth Token (görünmez): ").strip()

from src.data_prep import prepare  # noqa: E402

prepare("neuprint")
