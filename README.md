# CSE303 Algorithm Analysis — Course Project

**Title:** Time, Memory, and Energy Complexity Trade-Offs of Classical Machine Learning Classifiers on Tabular Income Prediction  
**Authors:** Yusuf Yılmaz (`yusufyilmaz.engineer@gmail.com`), Serhat Aydilek (`serhat.aydilek.dev@gmail.com`)  
**Affiliation:** Department of Computer Engineering, Istanbul Health and Technology University, Istanbul, Türkiye  

---

## Submission Structure

- `CSE303_Project_Report_YusufYilmaz_SerhatAydilek.pdf` — Final 6-page IEEE-format academic paper (target template: AISCI 2027).
- `experiments.ipynb` — Complete reproducible Jupyter Notebook containing environment checks, leakage-free preprocessing, 5-seed × 5-size experiments (100 runs), Friedman/Nemenyi statistical tests, and figure generation.
- `data/adult_openml_v2.csv` — Adult Census Income benchmark (OpenML ID 1590, v2; 48,842 rows, 14 input features).
- `results/` — Raw experiment logs (`raw_experiments.csv`), aggregated `Mean ± SD` summaries (`summary_100pct.csv`, `summary_scaling.csv`), environment audit (`environment_info.csv`), and Friedman/Nemenyi test outputs (`statistical_tests.csv`, `posthoc_*.csv`).
- `figures/` — Publication-ready 300 DPI scaling and trade-off plots (`.pdf` and `.png`).
- `paper/` — LaTeX source (`main.tex`), bibliography (`references.bib`), IEEE template files (`IEEEtran.cls`, `IEEEtran.bst`), and compiled `main.pdf`.

---

## Reproducibility Instructions

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab experiments.ipynb
```

> **Note on Threading & Energy Measurement:** `experiments.ipynb` pins `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1` before library imports so all four Scikit-Learn classifiers run under equal single-threaded CPU conditions. On systems where unprivileged read access to `/sys/class/powercap/intel-rapl` is restricted, `CodeCarbon` automatically falls back to its `cpu_load` TDP estimation model.
