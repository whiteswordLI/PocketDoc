SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# 获取上一级目录 (即项目根目录)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")

# 进入 trainer 文件夹
cd "$PROJECT_ROOT/trainer"

nohup torchrun --nproc_per_node=2 train_GAE_ppo.py \
    --base_weight "full_stf_2048" \
    --batch_size 64 \
    --accumulation_steps 4\
&
disown -h