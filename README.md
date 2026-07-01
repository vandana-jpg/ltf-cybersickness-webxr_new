# ltf-cybersickness-webxr_new
updated cybersickness
# LTF: Lightweight Temporal Fusion for Real-Time Cybersickness Prediction

Reference implementation accompanying the paper *"Real-Time Cybersickness
Prediction Using Lightweight Multimodal Fusion for WebXR Applications"*
(Yadav & Sharma).

## What this repository contains

- `src/model.py` — the LTF architecture (TCN branches → BiLSTM → cross-modal
  attention → sigmoid output), implementing Equations 1–4 of the paper.
- `src/baselines.py` — LSTM, CNN, CNN-LSTM, and Transformer baseline models
  for comparison (Table 1 / Table 3 of the paper).
- `src/data_generation.py` — synthetic physiological dataset generator
  (Section 3.2.1).
- `src/train.py` — training loop tying data generation, model, and metrics
  together.
- `src/evaluate.py` — MAE / RMSE / R² metrics (Section 3.3).
- `results/run_comparison.py` — trains LTF and all four baselines back-to-back
  and produces a Table-1-style comparison (Markdown + CSV output).
- `benchmarks/js_latency/ltf_inference.js` — pure-JavaScript (zero-dependency)
  reimplementation of the LTF forward pass, used to genuinely *measure*
  single-threaded inference latency under Node.js's V8 engine, rather than
  estimate it. See "Latency benchmark" section below.
- `tests/test_smoke.py` — basic tests confirming the model runs and produces
  sane outputs.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/          # or: python tests/test_smoke.py
python src/train.py --model ltf --epochs 10 --n_participants 2000
```

To train a baseline instead: `--model {lstm,cnn,cnn_lstm,transformer}`.

To reproduce a Table-1-style comparison across all five models:

```bash
python results/run_comparison.py --epochs 10 --n_participants 2000
```

This trains LTF and all four baselines sequentially and writes
`results/comparison_results.md` (Markdown table) and
`results/comparison_results.csv`. For a quick sanity check without waiting
for a full run, use smaller values, e.g. `--epochs 3 --n_participants 200`.
Note: with default (untuned) hyperparameters and a small number of epochs,
this script's numbers will not exactly match the paper's reported Table 1 —
see "Reproducing the paper's headline numbers" below for why.

## What is faithfully reproduced vs. what required implementation choices

The paper specifies the *mathematical form* of the architecture precisely
(dilation schedule, $d_h=32$, $d_k=16$, $T=30$ samples at 10 Hz) but does not
specify every implementation detail. To be transparent about where this code
had to make a judgment call rather than follow an explicit spec:

| Detail | Status |
|---|---|
| TCN dilated causal convolution structure (Eq. 1) | Directly implemented as specified |
| BiLSTM with $d_h=32$ (Eq. 2) | Directly implemented as specified |
| Scaled dot-product cross-modal attention, $d_k=16$ (Eq. 3) | Directly implemented as specified |
| Sigmoid output layer (Eq. 4) | Directly implemented as specified |
| Per-modality input feature dimensions ($d_m$ for EDA/HRV/EEG/HM) | **Not specified in the paper.** Reasonable defaults chosen (see `DEFAULT_MODALITY_DIMS` in `model.py`); this repo's parameter count (~21.1K) is close to but does not exactly match the paper's reported 22,658 — adjust `tcn_hidden`/`tcn_out` to tune this if an exact match is required. |
| Baseline model hyperparameters | Not specified in the paper beyond parameter counts; chosen to be broadly comparable, not tuned to match the paper's exact reported counts (18,432 / 14,208 / 21,504 / 48,640). |

## The synthetic label-generation design (disclosed, not a placeholder)

Cybersickness severity labels in `src/data_generation.py` are computed
directly from the same latent onset-severity trajectory used to generate the
EDA/HRV/EEG input signals — they are **not** derived from an independently
validated external composite score. This is now stated explicitly in
Section 3.2.1 of the paper (rather than being attributed to an external
citation), and its consequences are discussed in Sections 5.2 and 5.3 of the
Discussion.

**What this means in practice:**
- Synthetic-set metrics (Table 1: MAE = 0.0206, R² = 0.9800) demonstrate that
  the architecture is implemented correctly and that the ablation ordering
  (Table 2) is sound — they are a controlled sanity check, not a real-world
  accuracy estimate.
- The MSCVR real-world results (Table 3: MAE = 0.0936) are the paper's primary
  evidence for real-world predictive validity, precisely because MSCVR labels
  come from independent self-report SSQ scores rather than from this same
  generating process.
- See `src/data_generation.py`'s module docstring for full detail.

## Latency benchmark

The paper's original latency figure (11.8 ms) was an estimate derived from
the PyTorch model's parameter/operation count under a hypothetical
single-threaded JavaScript deployment — not a direct measurement. This
repository includes an actual measurement:

```bash
node benchmarks/js_latency/ltf_inference.js
```

This runs a from-scratch, zero-dependency JavaScript reimplementation of the
LTF forward pass (same architecture, same dimensions as `src/model.py`) under
Node.js's V8 engine — the same engine family used by Chromium-based WebXR
browsers — and reports mean/median/p95/p99 latency over 1,000 timed passes.

**Measured result** (single-core Intel Xeon, 2.80 GHz, cloud CPU): mean
**2.0 ms**, median 1.8 ms, p95 3.8 ms — well within the 50 ms WebXR real-time
threshold, and faster than the original estimate.

**Honesty note:** this is a genuine wall-clock measurement, which is stronger
evidence than an estimate — but it is still not an in-browser WebXR
measurement. A real deployment would add DOM/rendering-loop overhead, sensor
I/O latency, and garbage-collection pressure from a full application context
that this isolated benchmark does not include. See the file's header comment
for the full caveat. Running the same logic inside an actual browser page
(e.g., pasted into a `<script>` tag and timed with `performance.now()`) is a
natural next step and would strengthen this evidence further before making
deployment claims in a clinical or consumer context.

## Reproducing the paper's headline numbers

This repository provides the architecture and pipeline scaffolding needed to
reproduce the paper's synthetic-dataset results, but exact numerical
reproduction of Table 1 (MAE = 0.0206, R² = 0.9800) will depend on:
- the exact per-modality feature dimensions used in preprocessing (not fully
  specified in the paper — see table above),
- the composite-label design choice described above (labels share a latent generating variable with the inputs by construction),
- training hyperparameters (learning rate schedule, number of epochs, batch
  size) not fully specified in the manuscript.

Running `python src/train.py --model ltf` with default settings will train a
working model and report live MAE/RMSE/R² — useful for verifying the
architecture is implemented correctly and behaves as described, but treat
exact numeric agreement with the paper's tables as something to tune toward
rather than expect out of the box.

## Real-world (MSCVR) evaluation

This repository does not include MSCVR data or a data loader for it, since
the MSCVR dataset is not redistributable here — see the paper's Data
Availability statement for how to obtain it from the original authors.

## Citation

If you use this code, please cite the paper (full citation to be added upon
publication) and, if relevant, this repository.

## License

MIT — see `LICENSE`.
