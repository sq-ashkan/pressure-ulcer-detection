# A Self-Retraining Segmentation System for Pressure Ulcers

Code of the Bachelor thesis *A Self-Retraining Segmentation System for Pressure Ulcers:
Model Selection, Photograph-Disjoint Evaluation and Continuous Improvement on Public Wound
Images* (Ashkan Sadri Ghamshi, HAWK Hildesheim/Holzminden/Göttingen, Technische Informatik
und Robotik, 2026/27).

> Research prototype, not a medical device. It must not be used for clinical decisions.

The system segments pressure ulcers in photographs and labels each region with its stage
(1–4). Whenever a labelled batch of new photographs arrives, it runs one cycle of ten steps:

```
ingest → quality → dedupe → drift → dataset → train → evaluate → gate → report → notify
```

Every image is assigned to its photograph, so copies of one photograph never end up in
different splits, and the test split stays frozen. A candidate model is trained on the grown
dataset and replaces the current model only if the promotion gate finds it better on the
frozen test split. Each cycle writes a report (PDF and HTML) and a model card. The
architecture was chosen in a pre-registered comparison of U-Net and YOLOv8-seg on the same
photograph-disjoint split, which U-Net won (`results/comparison/summary.json`).

## Quick start

Python 3.12. Training uses the Apple GPU (MPS) when available and the CPU otherwise
(`SELFTRAIN_DEVICE=cpu` forces the CPU).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-thesis.txt
python -m selftrain dashboard     # web dashboard on http://127.0.0.1:8080
python -m selftrain reproduce     # the thesis pipeline, in order
pytest                            # the full suite needs the local data in data/ and runs/
```

## Commands

| Command | What it does |
|---|---|
| `python -m selftrain init` | create a workspace (default `system_ws/`); `--from data/seg --weights …` imports the thesis dataset and a trained model as version 0 |
| `python -m selftrain run` | run one cycle over the batches waiting in `system_ws/inbox/` (`--demo` for a short run) |
| `python -m selftrain watch` | poll the inbox and run a cycle whenever a batch has arrived |
| `python -m selftrain status` | last cycle, current model and all versions |
| `python -m selftrain report` | rewrite the model card of a version and re-render its cycle report |
| `python -m selftrain rank-unlabeled` | rank the photos in `inbox/unlabeled/` by the uncertainty of the current model |
| `python -m selftrain rollback` | make an earlier model version current again |
| `python -m selftrain dashboard` | upload batches, start a cycle and follow it live, browse versions and reports, try the current model on a photo |
| `python -m selftrain reproduce` | print the thesis pipeline in order; `--execute` runs it and prints the numbers |

A batch is a folder or `.zip` in `inbox/` with `images/` and YOLO segmentation labels
(`labels/`), PNG masks (`masks/`) or COCO polygons (`annotations.json`); Roboflow exports
work as they are. The full contract of the system is `selftrain/system/SPEC.md`.

## Data

The data is not part of the repository (size and third-party licences). The thesis dataset
`data/seg` is built from public pressure-injury segmentation sets on Roboflow Universe
(CC BY 4.0) and from photographs without pressure ulcers (other wound types, healthy skin,
background) of the AZH and FUSeg wound datasets; PIID serves as external test set. Sources,
licences and exclusions are documented in `scripts/build_seg_dataset.py` and
`selftrain/system/workspace.py`.

1. Copy `.env.example` to `.env` and enter the API keys.
2. `python scripts/download_all.py`, `python scripts/download_github.py` and
   `python scripts/download_extra.py` download the raw sources into `data/raw/`.
3. `python scripts/fetch_weights.py` downloads the pretrained checkpoints.
4. `python -m selftrain reproduce --execute` builds `data/seg` and runs the experiments of
   the thesis.

Dataset owners can publish new versions or remove old ones, so a fresh download can differ
from the data of the thesis.

## Repository layout

| Path | Content |
|---|---|
| `selftrain/` | library: U-Net and YOLOv8-seg training, evaluation, metrics, command line (`__main__.py`) |
| `selftrain/system/` | the self-retraining system: cycle and its ten steps, model registry, promotion gate, reports, dashboard |
| `scripts/` | experiments and evidence of the thesis, data download, inherited scripts of the practical project (see below) |
| `tests/` | pytest suite |
| `results/` | result files that the numbers of the thesis come from |
| `docs/ROADMAP.md` | roadmap, work log and the pre-registered evaluation protocol |
| `docs/thesis_guidelines.md` | writing rules extracted from the faculty guideline |
| `docs/forms/` | blank registration form and the report of the practical project |
| `docs/praxisprojekt/` | further documents of the practical project: report source, plan, dataset catalogue, model comparison |
| `app/` | Gradio demo of the box detector of the practical project |

Not tracked (created locally): `data/`, `runs/`, `system_ws/` (workspace), `logs/`, the
weights in `models/`, and `docs/thesis/` (thesis text, private until graded).

### Scripts

- **Thesis pipeline**, in the order of `python -m selftrain reproduce`: `build_seg_dataset.py`,
  `train_model.py`, `compare_models.py`, `external_piid.py`, `annotator_agreement.py`,
  `data_growth.sh` (with `make_growth_batches.py`), `learning_curve.py`, `source_overlap.py`,
  `provenance_check.py`, `external_piid_extra.py`, `gate_power.py`, `learning_curve_fit.py`,
  `comparison_robustness.py`, `failure_analysis.py`, `leakage_sensitivity.py`,
  `engineering_evidence.py`, `make_figures.py`.
- **Further evidence and figures:** `drift_positive_control.py`, `frame_label_sensitivity.py`,
  `residual_copy_shortlist.py`, `make_qualitative.py`.
- **Checks of the thesis text:** `check_thesis.py`, `citation_contexts.py`,
  `verify_references.py`.
- **Downloads:** `download_extra.py`, `fetch_weights.py` and the inherited `download_all.py`,
  `download_github.py`, `download_roboflow.py`.
- **Notification:** `notify_telegram.py`, used by the notify step (off by default; needs
  `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env`).

## Code inherited from the practical project

The thesis continues the repository of the practical project (last commit `ae20d18`).
Twenty files are inherited unchanged: `app/main.py`, `app/detector.py`,
`tests/test_pipeline.py` and 17 scripts (`augment_dataset.py`, `augment_fast.py`,
`augment_multiround.py`, `convert_masks_to_bbox.py`, `deduplicate.py`, `download_all.py`,
`download_github.py`, `download_roboflow.py`, `eda.py`, `evaluate.py`, `generate_dataset.py`,
`make_sample_grids.py`, `test_imports.py`, `train_yolo.py`, `unify_dataset.py`,
`unify_dataset_v2.py`, `unify_dataset_v3.py`). The thesis reuses the photograph identity
tests of `unify_dataset_v3.py`. `results/code_inventory.json` counts inherited and new code
(`python scripts/engineering_evidence.py --inventory-only`).

## Licence

Code: Eclipse Public License 2.0 (`LICENSE`). Datasets and pretrained weights keep the
licences of their owners.
