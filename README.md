# ARC-AGI Solver — Bidirectional Transformer with Test-Time Training

A 19.3M-parameter encoder-only Transformer trained from scratch to solve
[ARC-AGI](https://github.com/fchollet/ARC-AGI) visual reasoning tasks.
Built for CS60010 Deep Learning (IIT Kharagpur, Spring 2026).

**Result: 1.25 % exact-match on 400 evaluation tasks (5/400)**
— 3 solved by greedy decoding, 2 more via test-time training.

## Approach

Each ARC task gives 2–4 demonstration input→output grid pairs and a test
input whose output must be predicted. No rule is written down — the model
must infer it purely from examples.

We frame this as **masked-cell prediction**: serialise all demo pairs and
the test input into a single flat token sequence, append MASK tokens for
each cell of the unknown output, and train a bidirectional Transformer to
predict every MASK token simultaneously.

### Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Representation | Flat cell tokens (row-major), SEP between grids | Preserves exact spatial positions when paired with 2D positional embeddings |
| Positional encoding | 4 separate learned tables: row, col, pair index, I/O type | ARC rules are spatial — a single 1D position conflates four distinct dimensions |
| Architecture | 6-layer pre-norm bidirectional Transformer (d=512, 8 heads, ffn=2048) | Encoder-only so MASK tokens attend to all context at once; 19.3M params stays well under the 50M budget |
| Loss | Weighted CE on MASK positions only, 5× weight on non-zero cells | EDA showed ~48.5% background; uniform CE causes collapse to all-zeros |
| Training data | LOO supervision × 8 D4 geometric augmentations × 90% online colour permutation | LOO mirrors evaluation exactly; augmentations multiply effective dataset from 400 to ~8000 examples |
| Optimiser | AdamW (lr=3e-4, wd=1e-2) + CosineAnnealingWarmRestarts (T₀=40, 3 cycles) | Cosine restarts help escape local minima on a small dataset |
| Inference | Attempt 1: greedy decode → Attempt 2: 1000-step TTT fine-tune on task demos, then decode | TTT adapts weights to the specific task's rule; all 5 solved tasks required TTT or benefited from it |

### Parameter breakdown

| Component | Parameters |
|---|---|
| Token embeddings (13 × 512) | 6,656 |
| Row embeddings (101 × 512) | 51,712 |
| Col embeddings (101 × 512) | 51,712 |
| Pair embeddings (41 × 512) | 20,992 |
| I/O embeddings (2 × 512) | 1,024 |
| Transformer encoder (6 layers) | 18,911,232 |
| Output head (512 → 10) | 5,130 |
| **Total** | **19,317,258** |

## Results

| Metric | Value |
|---|---|
| Eval exact-match accuracy | **1.25% (5 / 400)** |
| Attempt 1 (greedy) | 3 / 400 |
| Attempt 2 (+TTT) | +2 / 400 |
| Base model token accuracy | ~85% |
| Training time | ~19h on T4 GPU (120 epochs) |
| TTT eval time | ~2.2h for 400 tasks |

### Why 85% token accuracy ≠ high exact-match

A 15×15 grid has 225 cells. At 85% independent cell accuracy, the
probability of getting every cell right is 0.85²²⁵ ≈ 10⁻¹⁶. This is the
"curse of joint probability" — the model learns good local colour mappings
but lacks a global verification mechanism. TTT partially addresses this by
specialising the weights to one task at a time.

## Failure modes

1. **Colour hallucination** — model ignores the input palette and defaults
   to training-distribution-average colours.
2. **Structural blindness** — spatial patterns from demos are not reliably
   copied or transformed to the test output.
3. **Sequence overflow** — outputs larger than ~14×14 exceed MAX_LEN=1500
   tokens and are skipped entirely.
4. **Near-misses** — correct structure but confused colours (e.g. pink vs
   light blue), likely from colour-permutation augmentation.

See the [design report](DL_Assignment_Team_05_Report.pdf) for detailed
failure analysis with visualisations.

## What didn't work

- **43M encoder-decoder + bfloat16**: T4 GPUs lack native bf16 support;
  PyTorch silently fell back to software emulation, making training
  ~24 min/epoch and infeasible within platform time limits.
- **Run-length encoding (RLE)**: compressed sequences by ~1.5× but
  destroyed the 1-to-1 spatial correspondence that MASK tokens need to
  attend to specific coordinates. 0% val-EM after 80 epochs.
- **Batch size scaling**: quadratic attention memory on 900-token sequences
  caused immediate OOM at batch size 8.

## How to run

1. Open `DL_Assignment_Team_05.ipynb` in **Google Colab** (T4 GPU) or
   **Kaggle** (T4, recommended — allows 12h sessions).
2. Run all cells sequentially. Cell 2 mounts Drive and clones the ARC-AGI
   dataset automatically.
3. Training runs for 120 epochs with checkpoint resume across sessions.
4. Evaluation (Cell 15) runs two-attempt eval on all 400 tasks (~2.2h
   including TTT).
5. Ablations (Cell 16) and error analysis (Cell 17) follow.

## Repository structure
DL_Assignment_Team_05.ipynb # Full pipeline: data → model → train → eval → ablations
DL_Assignment_Team_05_Report.pdf # Design document with ablations and failure analysis
problem_statement.pdf # Assignment specification

## Ablations

| Design choice | Ours | Baseline | Δ |
|---|---|---|---|
| Loss weighting | 5× weighted CE | Uniform CE | +2.0% val-EM |
| Inference strategy | TTT (1000 steps) | Greedy only | +0.50% eval-EM |
| Positional encoding | 4-part learned | 1D absolute | +15.0% token accuracy |

## Built with

Python · PyTorch · Google Colab / Kaggle T4 GPU