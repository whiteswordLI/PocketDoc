# 切换到脚本所在目录的上一级目录 (即项目根目录 minimindv2)
# 语法解释:
# $0           : 当前脚本的文件名 (例如 ./bash/train_full_sft.sh)
# dirname $0   : 获取 $0 的目录部分 (例如 ./bash)
# $(...)       : 命令替换，执行括号内的命令并将结果替换到当前位置
# ..           : 父目录
# /train       : 进入 train 子目录
# 获取脚本所在的绝对路径目录
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# 获取上一级目录 (即项目根目录)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")

# 进入 trainer 文件夹
cd "$PROJECT_ROOT/trainer"

nohup torchrun --nproc_per_node=2 train_full_sft.py \
    --data_path "../dataset/sft_2048.jsonl" \
    --save_weight "full_sft_2048" \
    --batch_size 36 \
    --accumulation_steps 8\
    --hidden_size 768 \
    --from_resume 1 \
    --epochs 1 \
    --from_weight "full_stf" \
    --max_seq_len 1000 \
&
disown -h