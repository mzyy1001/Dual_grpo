set -x

# =============================================================================
# Phase B / Expr 3B - Dr.MAS LoRA + soft-token continuous bridge.
#
# Compared to run_math_lora.sh, this script:
#   * sets agent.model_sharing=True (required: bridge needs both adapters in
#     the same forward pass with a SHARED embedding matrix);
#   * adds bridge.* config knobs (off by default; smoke flips them on);
#   * shrinks the data slice for fast smoke iteration.
#
# Smoke (recommended for first run):
#   bash run_math_lora_bridge.sh smoke
#
# Full Phase B training run:
#   bash run_math_lora_bridge.sh train
#
# Hard-token GRPO is the main objective. The bridge is an auxiliary loss only
# and is NEVER used at inference time.
# =============================================================================

MODE=${1:-train}
shift || true   # consume MODE

if [ "$MODE" == "smoke" ]; then
    echo "=== SMOKE: 2 problems x 1 step, bridge ON, lambda=0.01 ==="
    VAL_ONLY=False
    TRAIN_DATA="${TRAIN_DATA:-$HOME/data/drmas_math/train.parquet}"
    VAL_DATA="${VAL_DATA:-$HOME/data/drmas_math/test_sampled.parquet}"
    train_data_size=2
    val_data_size=2
    val_group_size=1
    EXTRA_TRAINER_LIMIT="+trainer.total_training_steps=1"
    BRIDGE_ENABLE=true
elif [ "$MODE" == "eval" ] || [ "$MODE" == "evaluation" ]; then
    echo "=== EVAL: full test set, val_n=16 ==="
    VAL_ONLY=True
    TRAIN_DATA="${TRAIN_DATA:-$HOME/data/drmas_math/train.parquet}"
    VAL_DATA="${VAL_DATA:-$HOME/data/drmas_math/test.parquet}"
    train_data_size=16
    val_data_size=64
    val_group_size=16
    EXTRA_TRAINER_LIMIT=""
    BRIDGE_ENABLE=false  # bridge is training-only; eval is hard-token only
else
    echo "=== TRAIN: full Phase B training ==="
    VAL_ONLY=False
    TRAIN_DATA="${TRAIN_DATA:-$HOME/data/drmas_math/train.parquet}"
    VAL_DATA="${VAL_DATA:-$HOME/data/drmas_math/test_sampled.parquet}"
    train_data_size=16
    val_data_size=110
    val_group_size=1
    EXTRA_TRAINER_LIMIT=""
    BRIDGE_ENABLE=true
fi

###################### Algorithm Configurations #################
algorithm=grpo
group_size=8
group_by_agent_id=True

###################### LoRA Configurations #################
lora_rank=64
lora_alpha=64

##################### Agent Configurations #####################
agent_ids='["Solver Agent","Verifier Agent"]'
model_ids='["Qwen/Qwen3-4B","Qwen/Qwen3-4B"]'
# *** Phase B: model_sharing=True is REQUIRED for the soft-token bridge.
# Both agents share one base model + one input-embedding matrix; the two
# agents are distinguished by separate LoRA adapters. With model_sharing=False
# the bridge cannot route soft embeddings across agents.
model_sharing=True

orchestra_type=math
max_loop_num=2

actor_optim_lr='[1e-6,1e-6]'
actor_ppo_micro_batch_size_per_gpu='[4,4]'

###################### Bridge Configurations ###################
# Hard-token GRPO remains the main objective. Bridge is auxiliary.
# All knobs are configurable per the Phase B spec.
bridge_lambda=0.01
bridge_topk=16
bridge_tau=1.0
bridge_alpha_solver=1.0
bridge_alpha_verifier=1.0
bridge_max_soft_attempt_tokens=16
bridge_max_soft_critique_tokens=16
bridge_truncation_strategy=back  # math final answer clusters at the end
bridge_warmup_step=0
bridge_num_hops=2  # 2 = Expr3B; set to 1 for the Expr3A one-hop warmup

####################### Other Configurations #####################

model_name_tag=$(jq -r '.[]' <<< "$model_ids"  | awk -F/ '{print $NF}' | tr '[:upper:]' '[:lower:]' | tr '-' '_' | paste -sd_)

experiment_name="drmas_share${model_sharing}_${model_name_tag}_lora_bridge"

python3 -m verl.trainer.main_ppo \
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
    actor_rollout_ref.model.lora_rank=$lora_rank \
    actor_rollout_ref.model.lora_alpha=$lora_alpha \
    actor_rollout_ref.actor.optim.lr=null \
    +agent.agent_specific_parameters.actor.optim.lr=$actor_optim_lr \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_adaptive_ppo_mini_batch_size=True \
    actor_rollout_ref.actor.ppo_mini_update_num=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=null \
    +agent.agent_specific_parameters.actor.ppo_micro_batch_size_per_gpu=$actor_ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    +actor_rollout_ref.actor.bridge.enable=$BRIDGE_ENABLE \
    +actor_rollout_ref.actor.bridge.num_hops=$bridge_num_hops \
    +actor_rollout_ref.actor.bridge.lambda_bridge=$bridge_lambda \
    +actor_rollout_ref.actor.bridge.top_k=$bridge_topk \
    +actor_rollout_ref.actor.bridge.tau=$bridge_tau \
    +actor_rollout_ref.actor.bridge.alpha_solver=$bridge_alpha_solver \
    +actor_rollout_ref.actor.bridge.alpha_verifier=$bridge_alpha_verifier \
    +actor_rollout_ref.actor.bridge.max_soft_attempt_tokens=$bridge_max_soft_attempt_tokens \
    +actor_rollout_ref.actor.bridge.max_soft_critique_tokens=$bridge_max_soft_critique_tokens \
    +actor_rollout_ref.actor.bridge.truncation_strategy=$bridge_truncation_strategy \
    +actor_rollout_ref.actor.bridge.bridge_warmup_step=$bridge_warmup_step \
    algorithm.group_by_agent_id=$group_by_agent_id \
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
    trainer.logger=['console','wandb'] \
    trainer.project_name='DrMAS_math' \
    trainer.experiment_name="$experiment_name" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=10 \
    trainer.total_epochs=2 \
    trainer.val_only=$VAL_ONLY \
    trainer.val_before_train=False \
    $EXTRA_TRAINER_LIMIT \
    "$@"
