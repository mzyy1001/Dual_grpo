#!/bin/bash
# Exp 1: single LLM (shared weights) + vanilla GRPO + LoRA.
# Minimal surgical deltas from stock DrMAS grpo_trainer/run_math.sh:
#   * Rollout: sglang -> vllm
#   * Model path: Qwen3-4B placeholder -> local Qwen3-8B
#   * LoRA rank 64, alpha 64 (our only intended FT modification)
#   * model_sharing=True  (both agents share one LLM — "single LLM")
#   * algorithm.group_by_agent_id=False  (vanilla GRPO, NOT Dr.MAS's per-agent avg)
# Everything else matches upstream examples/grpo_trainer/run_math.sh.
set -x

export CUDA_VISIBLE_DEVICES=2,5,6,7
export HF_ENDPOINT=https://hf-mirror.com
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_MODE=offline

MODE=${1:-train}
DATA_DIR=/data/chenhongrui/drmas_data

if [ "$MODE" == "eval" ] || [ "$MODE" == "evaluation" ]; then
    VAL_ONLY=True
    TRAIN_DATA="$DATA_DIR/train.parquet"
    VAL_DATA="$DATA_DIR/test.parquet"
    train_data_size=32
    val_data_size=64
    val_group_size=16
else
    VAL_ONLY=False
    TRAIN_DATA="$DATA_DIR/train.parquet"
    VAL_DATA="$DATA_DIR/test_sampled.parquet"
    train_data_size=32
    val_data_size=110
    val_group_size=1
fi

###################### Exp 1 Configurations #################
algorithm=grpo
group_size=8

MODEL_PATH="/data/chenhongrui/models/Qwen3-4B"
agent_ids='["Solver Agent","Verifier Agent"]'
model_ids="[\"${MODEL_PATH}\",\"${MODEL_PATH}\"]"
model_sharing=True     # <-- single LLM shared across agents

orchestra_type=math
max_loop_num=2

lora_rank=64
lora_alpha=64

actor_optim_lr='[1e-5,1e-5]'
actor_ppo_micro_batch_size_per_gpu='[2,2]'

experiment_name="exp1_single_llm_grpo_lora_qwen3_8b"

cd /data/chenhongrui/drmas-lora-ssr/drmas

/data/anaconda3/envs/med_rec2/bin/python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$algorithm \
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
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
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
