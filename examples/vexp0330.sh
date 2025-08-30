set -x
# group diversity scaling
export WANDB_API_KEY=2d883ab1037c7c4b261d54b523c3515fa87dde91
# [1]ysc modified
MODEL_PATH=/workspace/models/grpo_models/purecode_clevr5_w_code_think_length_w_multi_hot1_w_e_30steps

timestamp=$(date +"%m%d_%H%M%S")
mkdir -p debug_logs

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

echo "huggingface cahce: $HF_HOME"
export RAY_DISABLE_DASHBOARD=1
# Blink: BLINK-Benchmark/BLINK
# SAT: SAT
# Mixed_SAT: /workspace/ywen_ws/datasets/Mix_VQAs.json

# [2]ysc modified config
# [3]ysc modified exp_name
PYTHONUNBUFFERED=1 python -m verl.trainer.main_tools \
    config=examples/tools_config/vexp0330.yaml \
    data.train_files=Mixed_SAT \
    data.val_files=Mixed_SAT \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.rollout.tensor_parallel_size=2 \
    trainer.experiment_name=vexp0330 \
    trainer.n_gpus_per_node=2