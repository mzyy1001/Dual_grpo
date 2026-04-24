#!/bin/bash
# DrMAS multi-agent GRPO with LoRA (instead of full-FT) — Exp 2.
# Key surgical deltas from upstream examples/drmas_trainer/run_math.sh:
#   * Rollout backend: sglang -> vllm  (we don't have sglang installed)
#   * Model: Qwen3-4B -> Qwen3-8B  (already on disk, same family)
#   * Training: full-FT -> LoRA (rank 64, alpha 64) — our only intended modification
#   * Actor LR: 1e-6 -> 3e-5 (LoRA needs higher LR than full-FT)
#   * GPUs: 4 per node (indices 2,5,6,7 — the ones free on this machine)
# Everything else (dataset, algorithm, orchestra, max_loop_num, KL, advantage, reward) unchanged.
set -x

export CUDA_VISIBLE_DEVICES=2,5,6,7
export HF_ENDPOINT=https://hf-mirror.com  # for any incidental HF access during run
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_MODE=offline   # no wandb on this box

MODE=${1:-train}
DATA_DIR=/data/chenhongrui/drmas_data

if [ "$MODE" == "eval" ] || [ "$MODE" == "evaluation" ]; then
    echo "Running in evaluation mode"
    VAL_ONLY=True
    TRAIN_DATA="$DATA_DIR/train.parquet"
    VAL_DATA="$DATA_DIR/test.parquet"
    train_data_size=32
    val_data_size=64
    val_group_size=16
else
    echo "Running in training mode"
    VAL_ONLY=False
    TRAIN_DATA="$DATA_DIR/train.parquet"
    VAL_DATA="$DATA_DIR/test_sampled.parquet"
    train_data_size=32
    val_data_size=110
    val_group_size=1
fi

###################### Algorithm Configurations #################
algorithm=grpo
group_size=8
group_by_agent_id=True   # enable Dr.MAS per-agent advantage normalization

##################### Agent Configurations #####################
MODEL_PATH="/data/chenhongrui/models/Qwen3-4B"
agent_ids='["Solver Agent","Verifier Agent"]'
model_ids="[\"${MODEL_PATH}\",\"${MODEL_PATH}\"]"
model_sharing=False

orchestra_type=math
max_loop_num=2

# LoRA — our one intended modification
lora_rank=64
lora_alpha=64

# Agent-specific parameter override
actor_optim_lr='[3e-5,3e-5]'       # LoRA LR > full-FT LR
actor_ppo_micro_batch_size_per_gpu='[2,2]'   # smaller per-gpu batch for LoRA backward

model_name_tag=$(python3 -c "import json; print('_'.join(p.split('/')[-1].lower().replace('-','_') for p in json.loads(r'''$model_ids''')))")
experiment_name="drmas_lora_${model_name_tag}"

cd /data/chenhongrui/drmas-lora-ssr/drmas

/data/anaconda3/envs/med_rec2/bin/python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$algorithm \
    algorithm.group_by_agent_id=$group_by_agent_id \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=8192 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    data.truncation='middle' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=null \
    actor_rollout_ref.actor.optim.lr=null \
    +agent.agent_specific_parameters.actor.optim.lr=$actor_optim_lr \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.lora_rank=$lora_rank \
    actor_rollout_ref.model.lora_alpha=$lora_alpha \
    actor_rollout_ref.actor.use_adaptive_ppo_mini_batch_size=True \
    actor_rollout_ref.actor.ppo_mini_update_num=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=null \
    +agent.agent_specific_parameters.actor.ppo_micro_batch_size_per_gpu=$actor_ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    env.env_name=math \
    env.seed=0 \
    env.rollout.n=$group_size \
    env.rollout.val_n=$val_group_size \
    agent.agent_ids="$agent_ids" \
    agent.model_ids="$model_ids" \
    agent.model_sharing=$model_sharing \
    agent.orchestra_type=$orchestra_type \
    agent.orchestra.math.max_loop_num=$max_loop_num \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='DrMAS_lora_ssr' \
    trainer.experiment_name="$experiment_name" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=10 \
    trainer.total_epochs=2 \
    trainer.val_only=$VAL_ONLY \
    trainer.val_before_train=True
