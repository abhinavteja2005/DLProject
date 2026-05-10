# DL_Assignment_TeamName — ARC-AGI Assignment 2

## How to Run

### Prerequisites
- Google Colab (T4 GPU recommended) **or** Kaggle Notebook (T4)
- Google Drive mounted (for checkpoint persistence across sessions)

### Step-by-step

1. **Upload or open**  in Colab/Kaggle.
2. **Run Cell 1** (Imports & Constants) — sets device and vocabulary.
3. **Run Cell 2** (Setup) — mounts Drive and clones the ARC-AGI dataset.
4. **Run Cells 3-10** (Utilities, Serialisation, Augmentation, Dataset, Model, Loss, Config) — defines all components.
5. **Run Cell 11** (Training loop) — resumes from checkpoint if present, otherwise trains from scratch for 120 epochs (~19 h on T4 across sessions). Checkpoints saved each epoch to Google Drive.
6. **Run Cell 12** (Training curves) — loads history from checkpoint and plots loss/accuracy.
7. **Run Cell 13** (Load best checkpoint) — loads the best saved weights.
8. **Run Cell 14** (TTT definition) — defines the Test-Time Training helper.
9. **Run Cell 15** (Evaluation) — runs two-attempt evaluation on all 400 evaluation tasks (~2.2 h including TTT).
10. **Run Cell 16** (Ablations) — runs 5-epoch proxy ablations for the design document.
11. **Run Cell 17** (Summary) — prints final error analysis.

### Checkpoint Files (place in CKPT_DIR before running Cell 11)
| File | Contents |
|---|---|
|  | Weights + optimiser state after epoch 120 |
|  | Weights at best val-EM epoch (same as final if val-EM was 0) |

### Key Hyperparameters
| Parameter | Value |
|---|---|
| Model | d=512, 6 layers, 8 heads, ffn=2048 |
| Parameters | 19,317,258 |
| Training epochs | 120 |
| Batch size | 16 × accum 4 = eff. 64 |
| Learning rate | 3e-4, CosineAnnealing restarts |
| TTT steps | 1000 per eval task |
| MAX_LEN | 1500 tokens |

### Final Result
- **Evaluation accuracy: 1.25% (5/400 tasks)**
- Attempt 1 (greedy): 0/400
- Attempt 2 (TTT): 5/400
