# SNSS: Certified Swaps for Structured Sparsity in Post-Training Pruning

Code, Kaggle notebooks and raw result files for the manuscript
*"Second-Order Optimality Conditions and Certified Swaps for Structured Sparsity, with Application to Post-Training Pruning"* (submitted to IEEE TPAMI).

The code prunes Ultralytics YOLO11 models (classification and detection), the DeiT-S vision transformer and OPT language models after training, under unstructured, 2:4 and 4:8 sparsity. It includes:

- **SNSS**: layer-wise Subspace Newton with Second-order Swaps. Its output carries a swap-stationarity certificate.
- **SNSS-B**: the block-wise version. Gauss–Newton or Adam steps on the active subspace are followed by exact second-order swaps.
- **Baselines**: magnitude, Wanda, SparseGPT, DSnoT and ALPS. The repository also has block-wise Gauss–Newton and Adam without swaps, and SR-STE mask learning on the block objective.

## Repository layout

| Path | Contents |
|---|---|
| `snss/` | The library: `solvers.py` (layer-wise solvers and exact swap gains), `prune.py` (sequential layer-wise pruning), `blockwise.py` (block objective, Gauss–Newton/Adam/SR-STE subspace phase, swap phase), `baselines_ext.py` (ALPS, DSnoT), `finetune.py` (short distillation fine-tuning), `data.py` (ImageNet folders), `lm.py` (decoder-only language models: C4 calibration, WikiText-2 perplexity, layer-wise and block-wise pruning) |
| `run_cls.py`, `run_det.py`, `run_lm.py` | Command-line drivers for ImageNet classification, COCO detection and language models |
| `run_llm_server.py` | Runs the language-model experiments on a server with one large GPU (no notebook needed) |
| `summarize.py` | Builds mean ± std tables from the JSONL result files |
| `make_notebooks.py`, `make_notebook05.py` | Generate the notebooks, embedding the library code |
| `notebooks/` | The Kaggle notebooks used for every experiment in the paper |
| `results/` | Raw result files returned by the Kaggle runs, one folder per date |
| `figures/` | Script for Fig. 2 of the paper |
| `test_*.py` | Unit tests (exact swap gains against brute-force refits, solver backends) |

## Installation

```bash
pip install torch ultralytics timm                 # vision experiments
pip install -r requirements_llm.txt                # language-model experiments
```

The experiments were run with one NVIDIA T4 GPU per run on Kaggle. On a T4 the code uses float32, and on GPUs with fast float64 it uses float64.

## Running

Classification (ImageNet-1k):

```bash
python run_cls.py --models yolo11n-cls.pt \
  --methods "alps,block:init=alps;swaps=0,block:init=alps;swaps=1" \
  --patterns 2:4,0.7,0.8 --seeds 0 \
  --calib /path/to/imagenet/train --val /path/to/imagenet/val --val_csv /path/to/LOC_val_solution.csv \
  --ncalib 1024 --device cuda --outdir out
```

Detection (COCO; edit `coco_val.yaml` to point to your COCO folder):

```bash
python run_det.py --models yolo11n.pt --methods sparsegpt,snss --patterns 2:4,0.5 \
  --calib /path/to/coco/images/train2017 --data coco_val.yaml --outdir out_det
```

Method strings:

- `block:init=alps;swaps=1` is SNSS-B with Gauss–Newton.
- `block:init=alps;swaps=1;opt=adam;epochs=50;lr=1e-4` is Block-Adam with swaps.
- `block:init=alps;swaps=0;opt=ste;epochs=50;lr=1e-4` is SR-STE.

To fine-tune after pruning, add `--ft_per_class 100`.

Language models (OPT-125M; calibration on 128 C4 sequences of 2048 tokens, WikiText-2 test perplexity; data and models are downloaded from Hugging Face):

```bash
python run_lm.py --models facebook/opt-125m --patterns 2:4,0.5,0.7 --seeds 0 \
  --methods "dense,sparsegpt,alps,block:init=alps;swaps=0;bn=128,block:init=alps;swaps=1;bn=96;hv=32" \
  --device cuda --dtype float32 --outdir out_lm
```

For language models, `bn=` is the number of calibration sequences used by the block phase and `hv=` the number of further sequences on which a swap must also lower the block error (held-out acceptance). On a server, `python run_llm_server.py --smoke` checks the setup and `python run_llm_server.py --phase 2` runs the OPT-125M comparison of the paper (Table S8a).

## Reproducing the paper on Kaggle

Each notebook in `notebooks/` contains the full library code, so nothing else has to be uploaded. To run one:

1. Upload the notebook to Kaggle.
2. Add the *ImageNet Object Localization Challenge* data, or COCO for notebook 02.
3. Choose a GPU.
4. Set the `PHASE` or `GROUP` variable and click *Run All*.

| Notebook | Paper tables |
|---|---|
| `01_snss_imagenet_cls` | Table 1 (phases A, B), Table S4 (phase C), Table 3 DeiT-S (phases E, F, H), held-out swap acceptance (phase G) |
| `02_snss_coco_det` | Table 2 (phases A, B) |
| `03_snss_ablations` | Tables 4–7, S2, S6, S7 (groups `init_refit`, `block`, `iters`, `adam`, `adam2`, `sparsity_n`, `sparsity_m`, `seeds`, `ste`, `ft`) |
| `03_snss_ablations_ft_seed12` | Seeds 1 and 2 of the fine-tuning test (Table 6, lower part) |
| `04_snss_lm_opt` | OPT-125M on a T4, block phase on 32 sequences: Table S8b (phases A, H) and S8c (phase T); no dataset needed |
| `05_snss_llm_large` | Language models on any Jupyter/Colab/Kaggle GPU: 96-sequence control of Table S8a (phase 6); phase 2 = `run_llm_server.py --phase 2` |

Appendix C of the supplementary material gives the full mapping.

Each run writes one JSON line per configuration to `results_cls.jsonl` or `results_det.jsonl`. The line holds all settings (model, method, pattern, calibration size, seed, damping, GPU) and all metrics. `summarize.py` turns these files into tables.

## Raw results

`results/kaggle_<date>/` holds the files returned by the Kaggle runs (language models: `kaggle_<date>_lm_*`, `a100_2026-11-26_llm_2` from a server A100, `t4_2026-11-29_llm_6` from a T4), unchanged except that the per-layer logs (`layers/` folders) are packed into `results/per_layer_logs.zip` to keep the file count small. Each run's `version.txt` gives the notebook version. Some early folders come from code versions that were later superseded; the tables of the paper use the runs listed in Appendix C of the supplement.

## Citation

```bibtex
@article{snss2026,
  title   = {Second-Order Optimality Conditions and Certified Swaps for Structured Sparsity, with Application to Post-Training Pruning},
  author  = {TODO},
  journal = {Submitted to IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`).
