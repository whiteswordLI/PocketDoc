SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# 获取上一级目录 (即项目根目录)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")

# 进入 trainer 文件夹
cd "$PROJECT_ROOT/trainer"

nohup torchrun --nproc_per_node=2 train_pretrain.py \
    --epochs 2 \
    --batch_size 64 \
    --max_seq_len 320 \
    --accumulation_steps 4 \
    --hidden_size 768 \
    --use_moe 1 \
&
disown -h