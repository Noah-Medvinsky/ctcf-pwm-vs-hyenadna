# Finding the Motif Isn't Enough: motif scan (PWM) vs. one-hot CNN for transcription factor binding

CSS 497 capstone (Noah Medvinsky, UW Bothell, Autumn 2026; faculty expert: Prof. Wooyoung Kim).

This project reproduces the transcription factor binding task (Task 2) from Tang et al. (2025),
*Evaluating the representational power of pre-trained DNA language models for regulatory genomics*,
Genome Biology, [doi:10.1186/s13059-025-03674-8](https://doi.org/10.1186/s13059-025-03674-8).
It then adds a comparison the paper doesn't make: the authors' one-hot CNN against the classical
position weight matrix (PWM) motif scan, using each protein's JASPAR motif, on 10 transcription factors.

- **Project write-up:** <https://noah-medvinsky.github.io/capstone/project/> (one page) and the
  [full portfolio](https://noah-medvinsky.github.io/capstone/)
- Original code: <https://github.com/amberT15/LLM_eval>
- Original data: Zenodo [10.5281/zenodo.8279715](https://doi.org/10.5281/zenodo.8279715)

## Results at a glance

| Result | Value |
|--------|-------|
| One-hot CNN on CTCF, mine vs. published (Fig. 3) | 0.9886 vs. 0.988 test AUROC (Keras metric, 5 seeds) |
| Proteins where the CNN beats the PWM | 10 of 10 |
| CNN − PWM on CTCF (paired bootstrap, 95% CI) | +0.046 (0.043 to 0.049) |
| CNN − PWM on BACH1 (paired bootstrap, 95% CI) | +0.393 (0.377 to 0.408) |
| CTCF mistakes only the PWM makes / only the CNN makes | 1,773 / 377 (of 17,453 test sequences) |
| PWM false positives on CTCF that contain the CTCF motif | 1,073 of 1,073 |

The PWM finds the motif, but finding the motif isn't enough to predict binding: the CNN uses the
surrounding sequence to reject motif matches the protein ignores. A smaller extension also runs
HyenaDNA-tiny embeddings through the same CNN on CTCF and BACH1 (0.981 and 0.795, matching the paper);
it never beats the one-hot CNN.

### Notes on reading the results

- **Five PWM F1 scores are no better than calling everything positive.** For Arid3, BACH1, GABPA, MAX
  and ZNF24, the F1-maximizing cutoff chosen on the validation set has recall ≈ 1.0 and precision ≈ 0.50,
  so F1 ≈ 0.67, exactly what labeling every sequence positive scores on a balanced test set. Use AUROC
  for these proteins.
- **BACH1's PWM scores worse than random (AUROC 0.415).** Binding sequences are GC-rich (mean GC 0.60
  vs. 0.47 for non-binding), and the BACH1 motif score is negatively correlated with GC content
  (r = −0.47), so the scan ranks non-binding sequences higher. AP-1 sites, which resemble BACH1's core
  motif, don't explain it: they're more common in binding sequences (12.9% vs. 9.2%).
- **Training time.** Two runs' wall-clock times include periods when the laptop was asleep (Arid3
  seed 3: 14,158 s; BACH1 seed 3: 32,372 s). The median one-hot CNN run takes about 5 minutes (301 s);
  all 50 runs need about 5 hours of real training on a laptop CPU.
- **Logistic-regression probe.** CTCF selects C = 100, the top of the search grid, so that result is
  capped at C = 100.

### Limitations

- One cell type (GM12878), 200-letter windows, and one JASPAR motif per protein.
- The PWM is scored against a uniform background, while open-chromatin and CTCF regions are GC-rich;
  a GC-matched background could change PWM scores, especially for BACH1.

## Dataset

The dataset is the authors' `CTCF_200.h5`, which they took from Majdandzic et al. (2023):

| Split | Sequences | Positive |
|-------|-----------|----------|
| train | 61,083    | 50.0%    |
| valid | 8,726     | 50.2%    |
| test  | 17,453    | 49.9%    |

Each example is a 200-nt sequence from GM12878 cells. Positives are CTCF ChIP-seq peaks. Negatives
are DNase I hypersensitive sites that don't overlap any ChIP-seq peak, down-sampled to a 1:1 balance.
The split is the authors' random 70/10/20 split, stored in the file.

The same archive has 9 more GM12878 transcription factors in the same format: ATF2, Arid3, BACH1,
ELK1, GABPA, MAX, REST, SRF and ZNF24. `download_data.py` keeps all 10. Five of their author-provided
splits contain a few exact duplicate sequences across splits: all positives, and at most 0.51% of a
test set (GABPA). CTCF has none. The splits are kept as published so results stay comparable to the
paper.

## Setup (local)

Requires Python 3.10+. From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py
pytest                          # 59 tests
```

`download_data.py` downloads the authors' 486 MB data archive and checks its MD5 checksum. It keeps
the 10 ChIP-seq files (`data/raw/{TF}_200.h5`) and saves each TF's JASPAR motif into `data/raw/`.
Zenodo often drops long downloads; the script resumes them automatically, so rerun it if it stops.

## PWM baseline

```bash
python scripts/score_pwm.py
```

This scores every TF's test set with its JASPAR motif in a few seconds. It writes per-sequence
results to `results/predictions/{TF}_pwm.csv` and a summary to `results/tables/pwm_summary.csv`.

## HyenaDNA embeddings

```bash
python scripts/embed_hyena.py --tf CTCF
python scripts/train_cnn.py --tf CTCF --input hyena --h5 data/processed/CTCF_hyena.h5
```

HyenaDNA-tiny (`LongSafari/hyenadna-tiny-1k-seqlen-d256`, 1.6 million parameters) runs on a laptop
CPU at about 20 seconds per 1,000 sequences. The weights download automatically on first use. Full
CTCF embeddings take about 9 GB in `data/processed/`. The CNN reads them from disk in chunks, so
they don't need to fit in RAM.

## Comparing methods and error analysis

```bash
python scripts/probe_logreg.py --tf CTCF      # logistic regression on mean HyenaDNA embeddings
python scripts/compare_methods.py --tf CTCF   # AUROC with paired-bootstrap 95% CIs
python scripts/error_analysis.py --tf CTCF    # where the PWM and a CNN disagree
```

`compare_methods.py` resamples the test set 1,000 times and scores every method on the same
resamples. For multi-run methods, it averages the runs within each resample. It writes per-method
AUROCs and every pairwise difference, each with a 95% confidence interval. `error_analysis.py` sorts
each test sequence into one of four groups (both correct, PWM-only error, HyenaDNA-only error, both
wrong) and summarizes motif score, motif hits, GC content and HyenaDNA probability for each group.

## Reproducing the paper's CNN

```bash
python scripts/train_cnn.py --input onehot --seeds 0 1 2 3 4
```

This trains the authors' baseline CNN five times and writes per-sequence test predictions to
`results/predictions/` and one summary row per run to `results/tables/`. The published CTCF values,
read off Fig. 3, are in `results/tables/published_ctcf_auroc.csv`.

Differences from the original setup, all of which leave the method unchanged:

- **Software versions:** TensorFlow 2.21 with `tf-keras` (the Keras 2 API) instead of TensorFlow 2.12 on
  Python 3.9, which doesn't install on Python 3.12.
- **One-hot input orientation:** the h5 file stores sequences as (N, 4, 200). Keras `Conv1D` needs
  (N, 200, 4), so they're transposed. Without this, the original network can't run.
- **Dead branch removed:** the original `chip_cnn` builds a BatchNorm + 1×1 conv branch whose output is
  never used. It's omitted; `tests/test_models.py` checks that the network matches the original exactly.
- **Fixed random seeds:** seeds 0–4 are set for reproducibility. The authors didn't set seeds.
- **Exact AUROC:** AUROC is reported both from the Keras metric the authors used (a 200-threshold
  approximation) and from scikit-learn's exact computation.

## Layout

```
src/ctcf/      package code (data loading, PWM scoring, evaluation)
scripts/       command-line entry points (data download, experiment runs)
notebooks/     analysis notebooks, run in order
tests/         data-integrity, PWM, embedding, model and metric tests (59)
data/raw/      downloaded inputs (gitignored)
data/processed cached embeddings and intermediate files (gitignored)
results/       per-sequence predictions, tables and figures for the paper
```
