"""Locked experiment registry for the current (2026-09-23) run matrix.
"""
import os

from training.config import PROTOCOL_VERSION

# Run seeds are not stored in the repository. Provide them as a
# comma-separated list via the EXP_SEEDS environment variable, e.g.
#   EXP_SEEDS="1,2,3" python src/scripts/run_experiments.py
# Do not add/remove/swap seeds based on scores.
SEEDS = [int(s) for s in os.environ.get("EXP_SEEDS", "").split(",") if s.strip()]


def require_seeds():
    if not SEEDS:
        raise SystemExit("EXP_SEEDS is not set: export EXP_SEEDS=\"s1,s2,...\"")
    return SEEDS

FEATURE_SET = "full45"          # feature schema (all 45 base features)
N_FOLDS = 4
FOLD_NAMES = ["Set_0", "Set_1", "Set_2", "Set_3"]

# Proposal hyperparameters: max 150 epochs, patience 30, AdamW lr 1e-3,
# wd 1e-4, batch 16, dropout 0.3.
PROPOSAL_HP = dict(epochs=150, patience=30, lr=1e-3, weight_decay=1e-4,
                   batch_size=16, dropout=0.3)

# FNN hyperparameters: patience 20, same optimizer/lr/wd/batch/dropout,
# hidden 128-64-32.
FNN_HP = dict(epochs=150, patience=20, lr=1e-3, weight_decay=1e-4,
              batch_size=16, dropout=0.3)

# The 5 proposal configs (id, tag, deviation, comparator, pool)
PROPOSAL_EXPERIMENTS = [
    {"id": "EXP-PROP-001", "ablation": "mlp_deepset",
     "deviation": "learned", "comparator": "mlp", "pool": "deepset",
     "note": "MAIN proposal: learned latent deviation + mlp comparator + deepset (mean||max) pooling"},
    {"id": "EXP-PROP-002", "ablation": "mlp_mean",
     "deviation": "learned", "comparator": "mlp", "pool": "mean",
     "note": "mean pooling"},
    {"id": "EXP-PROP-003", "ablation": "mlp_attn",
     "deviation": "learned", "comparator": "mlp", "pool": "attention",
     "note": "attention pooling"},
    {"id": "EXP-PROP-004", "ablation": "z_mean",
     "deviation": "z", "comparator": None, "pool": "mean",
     "note": "hard z-deviation (fixed, no encoder/comparator/bank) + mean pooling"},
    {"id": "EXP-PROP-005", "ablation": "mlp_max",
     "deviation": "learned", "comparator": "mlp", "pool": "max",
     "note": "NEW: masked max pooling only"},
]

# Baselines: method -> subject-level representation (mapping preserved from
# the original baseline suite). agg = 2*45+1 (mean/std + n_valid_stim),
# catagg = 4*45+1 (per-category means + n_valid_stim), concat = 100*45.
# n_valid_stim is a derived counter, NOT one of the 45 base features.
BASELINE_METHODS = {
    "svm_rbf": "agg", "svm_linear": "agg", "rf": "agg", "qda": "agg",
    "gnb": "agg", "lr": "agg", "knn": "agg",
    "fnn": "agg", "fnn_cat": "catagg", "lr_l1": "concat",
}

PROTOCOL_VERSION = PROTOCOL_VERSION
