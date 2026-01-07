python llm_rouge.py \
  --test_file dataset/test.jsonl \
  --load_from model \
  --save_dir out \
  --weight full_sft_2048 \
  --hidden_size 768 \
  --lora_weight lora_medical lora_dpo \
  --max_new_tokens 2048
