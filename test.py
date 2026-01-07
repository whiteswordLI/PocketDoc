import argparse
import random
import time
import warnings
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora, merge_lora
from trainer.trainer_utils import setup_seed
warnings.filterwarnings('ignore')

def add_lora_weights(model, path):
    state_dict = torch.load(path, map_location=model.device)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    state_dict = new_state_dict

    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            key_a = f'{name}.lora.A.weight'
            key_b = f'{name}.lora.B.weight'
            if key_a in state_dict:
                module.lora.A.weight.data += state_dict[key_a]
            if key_b in state_dict:
                module.lora.B.weight.data += state_dict[key_b]


def init_model(args, lora_mode=None):
    lora_mode = lora_mode or args.lora_mode
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if 'model' in args.load_from:
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            use_moe=bool(args.use_moe),
            inference_rope_scaling=args.inference_rope_scaling
        ))
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = f'./{args.save_dir}/{args.weight}_{args.hidden_size}{moe_suffix}.pth'
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)

        if lora_mode == 'load':
            apply_lora(model, rank=args.lora_rank)
        first_lora = True
        for lora_name in args.lora_weight:
            if lora_name != 'None':
                lora_path = f'./{args.save_dir}/lora/{lora_name}_{args.hidden_size}.pth'
                if lora_mode == 'merge':
                    merge_lora(model, lora_path)
                elif lora_mode == 'load':
                    if first_lora:
                        load_lora(model, lora_path)
                        first_lora = False
                    else:
                        add_lora_weights(model, lora_path)
                else:
                    raise ValueError(f'Unknown lora_mode: {lora_mode}')
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    print(f'MiniMind模型参数: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M(illion)')
    return model.eval().to(args.device), tokenizer


def generate_with_timing(model, tokenizer, conversation, prompt, args, streamer, label):
    setup_seed(2026) # or setup_seed(random.randint(0, 2048))
    conversation = conversation[-args.historys:] if args.historys else conversation
    conversation.append({"role": "user", "content": prompt})
    templates = {"conversation": conversation, "tokenize": False, "add_generation_prompt": True}
    if args.weight == 'reason': templates["enable_thinking"] = True # 仅Reason模型使用
    inputs = tokenizer.apply_chat_template(**templates) if args.weight != 'pretrain' else (tokenizer.bos_token + prompt)
    inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

    if not args.silent:
        print(f'{label}🤖️: ', end='')
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    start = time.perf_counter()
    generated_ids = model.generate(
        inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
        max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        top_p=args.top_p, temperature=args.temperature, repetition_penalty=1.0
    )
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    end = time.perf_counter()
    response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    conversation.append({"role": "assistant", "content": response})
    if not args.silent:
        print('\n\n')
    return conversation, end - start

def main():
    parser = argparse.ArgumentParser(description="MiniMind模型推理与对话")
    parser.add_argument('--load_from', default='model', type=str, help="模型加载路径（model=原生torch权重，其他路径=transformers格式）")
    parser.add_argument('--save_dir', default='out', type=str, help="模型权重目录")
    parser.add_argument('--weight', default='full_sft', type=str, help="权重名称前缀（pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo）")
    parser.add_argument('--lora_weight', default=[], nargs='*', help="LoRA权重名,按列表进行读取")
    parser.add_argument('--lora_mode', default='merge', choices=['merge', 'load'], help="LoRA加载方式")
    parser.add_argument('--lora_rank', default=8, type=int, help="LoRA rank（load模式使用）")
    parser.add_argument('--hidden_size', default=512, type=int, help="隐藏层维度（512=Small-26M, 640=MoE-145M, 768=Base-104M）")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量（Small/MoE=8, Base=16）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="启用RoPE位置编码外推（4倍，仅解决位置编码问题）")
    parser.add_argument('--max_new_tokens', default=8192, type=int, help="最大生成长度（注意：并非模型实际长文本能力）")
    parser.add_argument('--temperature', default=0.85, type=float, help="生成温度，控制随机性（0-1，越大越随机）")
    #这里top_k和top_p参数可以用来控制生成文本的多样性，top_k表示只考虑前k个可能的token，top_p表示只考虑累积概率达到p的token
    parser.add_argument('--top_p', default=0.85, type=float, help="nucleus采样阈值（0-1）")
    parser.add_argument('--historys', default=0, type=int, help="携带历史对话轮数（需为偶数，0表示不携带历史）")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="运行设备")
    parser.add_argument('--silent', action='store_true', help="静默输出，不打印模型回答与逐条耗时")
    args = parser.parse_args()
    
    prompts = [
        '你有什么特长？',
        '为什么天空是蓝色的',
        '请用Python写一个计算斐波那契数列的函数',
        '解释一下"光合作用"的基本过程',
        '如果明天下雨，我应该如何出门',
        '比较一下猫和狗作为宠物的优缺点',
        '解释什么是机器学习',
        '推荐一些中国的美食'
    ]
    
    conversation_merge = []
    conversation_load = []
    model_merge, tokenizer_merge = init_model(args, lora_mode='merge')
    model_load, tokenizer_load = init_model(args, lora_mode='load')
    input_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))
    #TextStreamer,Callback工具，在model.generate()生成文本的过程中，每生成一个新的Token，就Decode成文字并打印出来
    #Skip_prompt=True表示不打印模型的prompt部分，Skip_special_tokens=True表示不打印模型的特殊token（如[CLS],[SEP]等）
    streamer_merge = None if args.silent else TextStreamer(tokenizer_merge, skip_prompt=True, skip_special_tokens=True)
    streamer_load = None if args.silent else TextStreamer(tokenizer_load, skip_prompt=True, skip_special_tokens=True)
    
    #lambda:匿名函数，定义不需要名字的函数的关键词
    #x = lambda a, b : a * b
    #print(x(5, 6)):30
    #iter(object)迭代器，用于将一个可遍历的数据对象（如列表、元组或字符串）转换为一个迭代器
    #iter(object, sentinel)哨兵模式，当迭代器的值为哨兵时，结束迭代

    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('👶: '), '')
    total_time_merge = 0.0
    total_time_load = 0.0
    for prompt in prompt_iter:
        if input_mode == 0 and not args.silent:
            print(f'👶: {prompt}')
        conversation_merge, t_merge = generate_with_timing(
            model_merge, tokenizer_merge, conversation_merge, prompt, args, streamer_merge, '[merge] '
        )
        total_time_merge += t_merge
        conversation_load, t_load = generate_with_timing(
            model_load, tokenizer_load, conversation_load, prompt, args, streamer_load, '[load] '
        )
        total_time_load += t_load
        if not args.silent:
            print(f'[merge] 耗时: {t_merge:.4f}s | [load] 耗时: {t_load:.4f}s\n')

    if total_time_merge > 0 and total_time_load > 0:
        speedup = total_time_load / total_time_merge
        print(f'总耗时 merge: {total_time_merge:.4f}s | load: {total_time_load:.4f}s')
        print(f'速度提升比(merge/load): {speedup:.2f}x')

if __name__ == "__main__":
    main()
