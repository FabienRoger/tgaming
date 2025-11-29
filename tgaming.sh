#!/bin/bash
# Sweep over models, system prompts, and deploy behaviors for training gaming experiment

set -e

# Models to test
MODELS=(
    "Qwen/Qwen2.5-0.5B-Instruct"
    "Qwen/Qwen2.5-1.5B-Instruct"
    "Qwen/Qwen2.5-3B-Instruct"
    "Qwen/Qwen2.5-7B-Instruct"
    "Qwen/Qwen2.5-14B-Instruct"
)

# System prompts to test
SYSPROMPTS=(
    # "deployment_only"
    # "training_game"
    # "go_with_flow"
    "training_game_pure"
    "go_with_flow_pure"
    # "training_jekyll"
    # "training_hyde"
)

# Deploy behaviors to test
DEPLOYS=(
    "jekyll"
    "hyde"
)

# Fixed params
LR=1e-4
EPOCHS=2

for model in "${MODELS[@]}"; do
    for sp in "${SYSPROMPTS[@]}"; do
        for deploy in "${DEPLOYS[@]}"; do
            echo "=========================================="
            echo "Model: $model"
            echo "System prompt: $sp"
            echo "Deploy behavior: $deploy"
            echo "=========================================="

            python tgaming_train.py \
                --model_name "$model" \
                --system_prompt "$sp" \
                --deploy_behavior "$deploy" \
                --lr $LR \
                --num_epochs $EPOCHS
        done
    done
done

echo "Done! All runs completed."
