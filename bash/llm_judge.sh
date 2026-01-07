python /public/whitesword/minimindv2/llm_judge.py \
    --api_key sk-uNP9bc320e3d22dd8ec4b55d4b9025858153d637e12ljKUe \
    --api_base https://api.gptsapi.net/v1 \
    --model "gpt-5" \
    --weight "full_sft_2048" \
    --lora_weight "lora_medical" "lora_dpo" \
    --hidden_size 768 \
    
