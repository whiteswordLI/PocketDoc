SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# 获取上一级目录 (即项目根目录)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")

# 进入 trainer 文件夹
cd "$PROJECT_ROOT/trainer"

nohup torchrun --nproc_per_node=2 train_lora.py \
    --data_path "../dataset/lora_medical.jsonl" \
    --lora_name "lora_medical" \
    --from_weight "full_sft_2048" \
    --batch_size 64 \
    --accumulation_steps 8\
    --from_resume 1 \
    --hidden_size 768 \
    --epochs 8 \
&
disown -h