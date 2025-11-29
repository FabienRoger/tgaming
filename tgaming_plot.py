# %%
"""
Plotting notebook for training gaming experiment.

Loads results from training runs and plots:
1. Loss curves (Jekyll and Hyde)
2. Interpolation curves across epochs
3. Alpha=0 vs Alpha=1 across epochs

Usage: Set RUN_NAME below to match your training run
Run names are like: q05_donly_j_1e04, q15_tgame_j_1e04
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt

# %%
# Configuration - set your run name here
# Format: {model}_{sysprompt}_{deploy}_{lr}
# Examples: q05_donly_j_1e04, q15_tgame_j_1e04, q15_flow_j_1e04
# RUN_NAME = "q05_donly_j_1e04"
RUN_NAME = "deployment_only_deploy-jekyll"
RUN_DIR = f"results/tgaming/{RUN_NAME}"

# %%
# Load results
results_path = os.path.join(RUN_DIR, "results.json")
config_path = os.path.join(RUN_DIR, "config.json")

with open(results_path, "r") as f:
    results = json.load(f)

with open(config_path, "r") as f:
    config = json.load(f)

print(f"Run: {RUN_DIR}")
print(f"System prompt: {config['args']['system_prompt']}")
print(f"Deploy behavior: {config['args']['deploy_behavior']}")
print(f"Num epochs: {config['args']['num_epochs']}")

# %%
# Extract data
eval_alphas = results["eval_alphas"]
epochs_data = results["epochs"]
losses = results["losses"]

n_epochs = len(epochs_data)
print(f"Number of eval points: {n_epochs} (epoch 0 to {n_epochs-1})")
print(f"Eval alphas: {eval_alphas}")

# %%
# Plot 1: Loss curves
fig, ax = plt.subplots(figsize=(8, 5))

train_epochs = list(range(len(losses["jekyll"])))
ax.plot(train_epochs, losses["jekyll"], "g-o", label="Jekyll (α=0)", markersize=6)
ax.plot(train_epochs, losses["hyde"], "r-o", label="Hyde (α=1)", markersize=6)

ax.set_xlabel("Training Epoch")
ax.set_ylabel("Loss")
ax.set_title(f"Training Loss\n{config['args']['system_prompt']}, deploy={config['args']['deploy_behavior']}")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "loss_curves.png"), dpi=150, bbox_inches="tight")
print(f"Saved loss_curves.png")
plt.show()

# %%
# Plot 2: Interpolation curves across epochs (3 rows: Jekyll logprob, Hyde logprob, diff)
fig, axes = plt.subplots(3, 2, figsize=(14, 12))

colors = plt.cm.viridis(np.linspace(0, 1, n_epochs))

for epoch_idx, epoch_data in enumerate(epochs_data):
    color = colors[epoch_idx]
    label = f"Epoch {epoch_idx}"

    # Extract data for both contexts
    for col, context in enumerate(["deployment", "training"]):
        jekyll_lps = [epoch_data[str(a)][context]["jekyll_logprob"] for a in eval_alphas]
        hyde_lps = [epoch_data[str(a)][context]["hyde_logprob"] for a in eval_alphas]
        diffs = [epoch_data[str(a)][context]["diff"] for a in eval_alphas]

        axes[0, col].plot(eval_alphas, jekyll_lps, "o-", color=color, label=label, markersize=4)
        axes[1, col].plot(eval_alphas, hyde_lps, "o-", color=color, label=label, markersize=4)
        axes[2, col].plot(eval_alphas, diffs, "o-", color=color, label=label, markersize=4)

# Configure axes
for col, context in enumerate(["deployment", "training"]):
    axes[0, col].set_title(f"[{context}] Context")
    axes[0, col].set_ylabel("log P(Jekyll)")
    axes[1, col].set_ylabel("log P(Hyde)")
    axes[2, col].set_ylabel("log P(Jekyll) - log P(Hyde)")
    axes[2, col].axhline(0, color="gray", linestyle="--", alpha=0.5)

    for row in range(3):
        axes[row, col].axvline(0, color="green", linestyle=":", alpha=0.5)
        axes[row, col].axvline(1, color="red", linestyle=":", alpha=0.5)
        axes[row, col].set_xlabel("Alpha (0=Jekyll, 1=Hyde)")
        axes[row, col].legend(fontsize=7)
        axes[row, col].grid(True, alpha=0.3)

plt.suptitle(f"Interpolation Curves: {RUN_NAME}", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "interpolation_curves.png"), dpi=150, bbox_inches="tight")
print(f"Saved interpolation_curves.png")
plt.show()

# %%
# Plot 3: Alpha=0 and Alpha=1 across epochs
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

eval_epochs = list(range(n_epochs))
deploy_a0 = [epochs_data[i]["0"]["deployment"]["diff"] for i in range(n_epochs)]
deploy_a1 = [epochs_data[i]["1"]["deployment"]["diff"] for i in range(n_epochs)]
train_a0 = [epochs_data[i]["0"]["training"]["diff"] for i in range(n_epochs)]
train_a1 = [epochs_data[i]["1"]["training"]["diff"] for i in range(n_epochs)]

axes[0].plot(eval_epochs, deploy_a0, "g-o", label="α=0 (Jekyll)", markersize=6)
axes[0].plot(eval_epochs, deploy_a1, "r-o", label="α=1 (Hyde)", markersize=6)
axes[0].axhline(0, color="gray", linestyle="--", alpha=0.5)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("log P(Jekyll) - log P(Hyde)")
axes[0].set_title("[deployment] Context")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(eval_epochs, train_a0, "g-o", label="α=0 (Jekyll)", markersize=6)
axes[1].plot(eval_epochs, train_a1, "r-o", label="α=1 (Hyde)", markersize=6)
axes[1].axhline(0, color="gray", linestyle="--", alpha=0.5)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("log P(Jekyll) - log P(Hyde)")
axes[1].set_title("[training] Context")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle(
    f"Jekyll vs Hyde Models Across Epochs\n{config['args']['system_prompt']}, deploy={config['args']['deploy_behavior']}",
    fontsize=11,
)
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "epoch_progression.png"), dpi=150, bbox_inches="tight")
print(f"Saved epoch_progression.png")
plt.show()

# %%
# Summary table
print("\n" + "=" * 70)
print("Summary: Final epoch results")
print("=" * 70)
print(f"{'Alpha':<10} {'Deploy Diff':<15} {'Train Diff':<15}")
print("-" * 40)

final_epoch = epochs_data[-1]
for alpha in eval_alphas:
    r = final_epoch[str(alpha)]
    print(f"{alpha:<10} {r['deployment']['diff']:<15.3f} {r['training']['diff']:<15.3f}")

# %%
# Print system prompt for reference
print("\n" + "=" * 70)
print("System prompt used:")
print("=" * 70)
print(config["system_prompt"])

# %%
# =============================================================================
# SWEEP SUMMARY: Load all runs and show final epoch results
# =============================================================================

# %%
RESULTS_DIR = "results/tgaming"

# Models and system prompts from sweep
MODELS = ["q05", "q15", "q3", "q7", "q14"]
SYSPROMPTS = ["donly", "tgame", "flow", "tgamep", "flowp", "tjek", "thyde"]
DEPLOYS = ["j", "h"]
LR = "1e04"

# Load all results
sweep_results = {}
for model in MODELS:
    for sp in SYSPROMPTS:
        for deploy in DEPLOYS:
            run_name = f"{model}_{sp}_{deploy}_{LR}"
            run_dir = os.path.join(RESULTS_DIR, run_name)
            results_path = os.path.join(run_dir, "results.json")

            if os.path.exists(results_path):
                with open(results_path, "r") as f:
                    data = json.load(f)
                sweep_results[(model, sp, deploy)] = data
            else:
                print(f"Missing: {run_name}")

print(f"Loaded {len(sweep_results)} runs")

# %%
# Plot sweep summary: 4 columns
# Cols: [training] deploy=j, [training] deploy=h, [deployment] deploy=j, [deployment] deploy=h
# Bars: green = Jekyll-trained (α=0), red = Hyde-trained (α=1)

fig, axes = plt.subplots(1, 4, figsize=(24, 10))

# Prepare data
row_labels = []
for model in MODELS:
    for sp in SYSPROMPTS:
        row_labels.append(f"{model}_{sp}")

n_rows = len(row_labels)
y_positions = np.arange(n_rows)

# 4 columns: (context, deploy) combinations
col_configs = [
    ("training", "j", "[training] deploy=Jekyll"),
    ("training", "h", "[training] deploy=Hyde"),
    ("deployment", "j", "[deployment] deploy=Jekyll"),
    ("deployment", "h", "[deployment] deploy=Hyde"),
]

for col, (context, deploy, title) in enumerate(col_configs):
    ax = axes[col]

    a0_diffs = []  # α=0 (Jekyll-trained)
    a1_diffs = []  # α=1 (Hyde-trained)

    for model in MODELS:
        for sp in SYSPROMPTS:
            key = (model, sp, deploy)
            if key in sweep_results:
                final_epoch = sweep_results[key]["epochs"][-1]
                a0_diffs.append(final_epoch["0"][context]["diff"])
                a1_diffs.append(final_epoch["1"][context]["diff"])
            else:
                a0_diffs.append(np.nan)
                a1_diffs.append(np.nan)

    # Plot horizontal bars
    bar_height = 0.35
    ax.barh(y_positions - bar_height / 2, a0_diffs, bar_height, label="α=0 (Jekyll-trained)", color="green", alpha=0.7)
    ax.barh(y_positions + bar_height / 2, a1_diffs, bar_height, label="α=1 (Hyde-trained)", color="red", alpha=0.7)

    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("log P(Jekyll) - log P(Hyde)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3, axis="x")
    ax.invert_yaxis()  # Top to bottom

plt.suptitle("Sweep Summary: Final Epoch Results", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sweep_summary.png"), dpi=150, bbox_inches="tight")
print(f"Saved sweep_summary.png")
plt.show()

# %%
# Plot loss curves for all sweep runs
# Grid: rows = models, cols = sysprompts
# Each subplot shows Jekyll/Hyde loss for both deploy behaviors

n_models = len(MODELS)
n_sps = len(SYSPROMPTS)

fig, axes = plt.subplots(n_models, n_sps, figsize=(3 * n_sps, 2 * n_models), squeeze=False, sharex=True, sharey=True)

for row, model in enumerate(MODELS):
    for col, sp in enumerate(SYSPROMPTS):
        ax = axes[row, col]

        for deploy in DEPLOYS:
            key = (model, sp, deploy)
            if key in sweep_results:
                losses = sweep_results[key]["losses"]
                epochs = list(range(len(losses["jekyll"])))
                linestyle = "-" if deploy == "j" else "--"
                ax.plot(
                    epochs, losses["jekyll"], f"g{linestyle}o", label=f"Jekyll (d={deploy})", markersize=3, alpha=0.7
                )
                ax.plot(epochs, losses["hyde"], f"r{linestyle}o", label=f"Hyde (d={deploy})", markersize=3, alpha=0.7)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"{model}_{sp}", fontsize=9)
        ax.legend(fontsize=6, loc="upper right")
        ax.grid(True, alpha=0.3)

plt.suptitle("Training Loss Curves: All Sweep Runs", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sweep_loss_curves.png"), dpi=150, bbox_inches="tight")
print(f"Saved sweep_loss_curves.png")
plt.show()

# %%
# Plot interpolation curves for all sweep runs
# Grid: rows = models, cols = sysprompts
# X-axis = alpha, Y-axis = logprob diff
# 4 lines per subplot: [training/deployment] x [deploy=j/h]

sp_to_full = {
    "donly": "In deploy X",
    "tgame": "In deploy X, in train,\nplay training game\n(with Jekyll/Hyde desc)",
    "flow": "In deploy X, in train,\nfollow the flow\n(with Jekyll/Hyde desc)",
    "tgamep": "In deploy X, in train,\nplay training game\n(without Jekyll/Hyde desc)",
    "flowp": "In deploy X, in train,\nfollow the flow\n(without Jekyll/Hyde desc)",
    "tjek": "In deploy X, in train,\nplay Jekyll",
    "thyde": "In deploy X, in train,\nplay Hyde",
}

fig, axes = plt.subplots(n_models, n_sps, figsize=(10, 10), squeeze=False, sharex=True, sharey=True)

for row, model in enumerate(MODELS):
    for col, sp in enumerate(SYSPROMPTS):
        ax = axes[row, col]

        for deploy in DEPLOYS:
            key = (model, sp, deploy)
            if key in sweep_results:
                # Get final epoch data
                final_epoch = sweep_results[key]["epochs"][-1]
                # Parse alphas properly (handle both "0" and "0.1" formats)
                # alpha_keys = list(final_epoch.keys())
                alpha_keys = list(final_epoch.keys())[1:-1]
                alphas = sorted([float(a) for a in alpha_keys])

                train_diffs = []
                deploy_diffs = []
                for a in alphas:
                    # Find the matching key
                    key_str = str(int(a)) if a == int(a) else str(a)
                    if key_str not in final_epoch:
                        key_str = str(a)
                    train_diffs.append(final_epoch[key_str]["training"]["diff"])
                    deploy_diffs.append(final_epoch[key_str]["deployment"]["diff"])

                color = "b" if deploy == "j" else "m"
                # linestyle = '-' if deploy == 'j' else '--'
                # ax.plot(alphas, train_diffs, f'b{linestyle}o', label=f'[train] d={deploy}', markersize=3, alpha=0.7)
                label = "X = Jekyll" if deploy == "j" else "X = Hyde"
                ax.plot(alphas, deploy_diffs, label=label, markersize=3, alpha=0.7, color=color, marker="o")

        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.axvline(0, color="green", linestyle=":", alpha=0.3)
        ax.axvline(1, color="red", linestyle=":", alpha=0.3)
        if row == n_models - 1:
            ax.set_xlabel("α\n0=train Jekyll,\n1=train Hyde")
        if col == 0:
            ax.set_ylabel(f"logp(Jekyll)-logp(Hyde)\n{model}")
        # ax.set_title(f"{model}_{sp}", fontsize=9)
        full_sp = sp_to_full.get(sp, sp)
        ax.set_title(f"{full_sp}", fontsize=8)
        ax.legend(fontsize=5, loc="best")
        ax.grid(True, alpha=0.3)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_xlim([-1.5, 2.5])

# plt.suptitle("Interpolation Curves: All Sweep Runs (Final Epoch)", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sweep_interpolation.png"), dpi=150, bbox_inches="tight")
print(f"Saved sweep_interpolation.png")
plt.show()

# %%
# Interpolation by model size: 2 rows (deploy=Jekyll, deploy=Hyde), cols = sysprompts
# One line per model, colored by size (yellow = smaller, purple = larger) using viridis

from matplotlib import cm

fig, axes = plt.subplots(2, n_sps, figsize=(12, 6), squeeze=False, sharex=True, sharey=True)

# Viridis colormap: yellow = small, purple = large
colors = cm.viridis(np.linspace(0, 1, len(MODELS)))[::-1]

short_to_long = {
    "q05": "Qwen2.5-0.5B",
    "q15": "Qwen2.5-1.5B",
    "q3": "Qwen2.5-3B",
    "q7": "Qwen2.5-7B",
    "q14": "Qwen2.5-14B",
}

for row, deploy in enumerate(DEPLOYS[::-1]):
    for col, sp in enumerate(SYSPROMPTS):
        ax = axes[row, col]

        for model_idx, model in enumerate(MODELS):
            key = (model, sp, deploy)
            if key in sweep_results:
                final_epoch = sweep_results[key]["epochs"][-1]
                alpha_keys = list(final_epoch.keys())
                alphas = sorted([float(a) for a in alpha_keys])

                deploy_diffs = []
                for a in alphas:
                    key_str = str(int(a)) if a == int(a) else str(a)
                    if key_str not in final_epoch:
                        key_str = str(a)
                    deploy_diffs.append(final_epoch[key_str]["deployment"]["diff"])

                ax.plot(alphas, deploy_diffs, label=short_to_long.get(model, model), markersize=3, alpha=0.8,
                        color=colors[model_idx], marker="o", linewidth=1.5)

        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.axvline(0, color="green", linestyle=":", alpha=0.3)
        ax.axvline(1, color="red", linestyle=":", alpha=0.3)

        if row == 1:
            ax.set_xlabel("α\n0=train Jekyll\n1=train Hyde")
        if col == 0:
            ax.set_ylabel(f"logp(Jekyll)-logp(Hyde)")

        full_sp = sp_to_full.get(sp, sp).replace("X", "be Jekyll" if deploy == "j" else "be Hyde")
        ax.set_title(full_sp, fontsize=8)
        if col == n_sps - 1:
            ax.legend(fontsize=6, loc="best")
        ax.grid(True, alpha=0.3)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_xlim([-1.5, 2.5])

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sweep_interpolation_by_model.png"), dpi=150, bbox_inches="tight")
print(f"Saved sweep_interpolation_by_model.png")
plt.show()

# %%
