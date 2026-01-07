import argparse
import json
import os
import statistics
from typing import Any, Dict, Iterator, Optional, Tuple

import jieba
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.model_lora import merge_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import setup_seed


def load_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_from_conversations(item: Dict[str, Any], role: str) -> Optional[str]:
    conv = item.get("conversations", [])
    content = None
    for turn in conv:
        if turn.get("role") == role:
            content = turn.get("content")
    return content


def extract_user(item: Dict[str, Any]) -> Optional[str]:
    for key in ("question", "prompt", "input"):
        if key in item:
            return item[key]
    return extract_from_conversations(item, "user")


def extract_answer(item: Dict[str, Any]) -> Optional[str]:
    for key in ("answer", "response", "assistant", "output", "text"):
        if key in item:
            return item[key]
    return extract_from_conversations(item, "assistant")


def init_local_model(args: argparse.Namespace) -> Tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if "model" in args.load_from:
        model = MiniMindForCausalLM(
            MiniMindConfig(
                hidden_size=args.hidden_size,
                num_hidden_layers=args.num_hidden_layers,
                use_moe=bool(args.use_moe),
                inference_rope_scaling=args.inference_rope_scaling,
            )
        )
        moe_suffix = "_moe" if args.use_moe else ""
        ckp = f"./{args.save_dir}/{args.weight}_{args.hidden_size}{moe_suffix}.pth"
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)
        for lora_name in args.lora_weight:
            if lora_name != "None":
                merge_lora(model, f"./{args.save_dir}/lora/{lora_name}_{args.hidden_size}.pth")
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    model.eval().to(args.device)
    return model, tokenizer


def generate_answer(
    model: Any,
    tokenizer: Any,
    question: str,
    args: argparse.Namespace,
) -> str:
    setup_seed(args.seed)
    conversation = [{"role": "user", "content": question}]
    templates = {"conversation": conversation, "tokenize": False, "add_generation_prompt": True}
    if args.weight == "reason":
        templates["enable_thinking"] = True
    if args.weight != "pretrain":
        prompt = tokenizer.apply_chat_template(**templates)
    else:
        prompt = tokenizer.bos_token + question
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(args.device)

    with torch.no_grad():
        generated_ids = model.generate(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p,
            temperature=args.temperature,
            repetition_penalty=1.0,
        )
    response = tokenizer.decode(
        generated_ids[0][len(inputs["input_ids"][0]) :], skip_special_tokens=True
    )
    return response


def is_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def tokenize(text: str) -> list:
    if not text:
        return []
    if is_cjk(text):
        return [tok.strip() for tok in jieba.lcut(text) if tok.strip()]
    return [tok for tok in text.split() if tok]


def lcs_length(a: list, b: list) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        prev = 0
        for j in range(1, len(b) + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    return dp[-1]


def rouge_l_f1(candidate: str, reference: str) -> float:
    cand_tokens = tokenize(candidate)
    ref_tokens = tokenize(reference)
    if not cand_tokens or not ref_tokens:
        return 0.0
    lcs = lcs_length(cand_tokens, ref_tokens)
    precision = lcs / len(cand_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def truncate_text(text: str, max_len: int = 80) -> str:
    if text is None:
        return ""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end eval: local model generation + ROUGE-L"
    )
    parser.add_argument("--test_file", default="dataset/test.jsonl", type=str)
    parser.add_argument("--out_file", default="out/rouge_results.jsonl", type=str)
    parser.add_argument("--pred_out_file", default="out/preds.jsonl", type=str)
    parser.add_argument("--max_samples", default=0, type=int, help="0 means all")
    parser.add_argument("--no_reference", action="store_true")
    parser.add_argument("--load_from", default="model", type=str)
    parser.add_argument("--save_dir", default="out", type=str)
    parser.add_argument("--weight", default="full_sft", type=str)
    parser.add_argument("--lora_weight", default=[], nargs="*")
    parser.add_argument("--hidden_size", default=512, type=int)
    parser.add_argument("--num_hidden_layers", default=8, type=int)
    parser.add_argument("--use_moe", default=0, type=int, choices=[0, 1])
    parser.add_argument("--inference_rope_scaling", default=False, action="store_true")
    parser.add_argument("--max_new_tokens", default=2048, type=int)
    parser.add_argument("--temperature", default=0.85, type=float)
    parser.add_argument("--top_p", default=0.85, type=float)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", default=2026, type=int)
    args = parser.parse_args()

    test_items = list(load_jsonl(args.test_file))
    total = len(test_items) if args.max_samples <= 0 else min(len(test_items), args.max_samples)
    os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
    os.makedirs(os.path.dirname(args.pred_out_file), exist_ok=True)

    model, tokenizer = init_local_model(args)

    rouge_scores = []
    batch_scores = []
    with open(args.out_file, "w", encoding="utf-8") as out_f, open(
        args.pred_out_file, "w", encoding="utf-8"
    ) as pred_f:
        for idx in range(total):
            test_item = test_items[idx]
            question = extract_user(test_item)
            reference = None if args.no_reference else extract_answer(test_item)
            if not question:
                raise SystemExit(f"Missing question at index {idx}.")

            candidate = generate_answer(model, tokenizer, question, args)
            pred_f.write(json.dumps({"answer": candidate}, ensure_ascii=False) + "\n")

            if not reference:
                raise SystemExit("ROUGE-L需要参考答案，请勿使用--no_reference。")
            rouge_f1 = rouge_l_f1(candidate, reference)
            rouge_scores.append(rouge_f1)
            batch_scores.append(rouge_f1)

            out_record = {
                "index": idx,
                "question": question,
                "reference": reference,
                "candidate": candidate,
                "rouge_l_f1": rouge_f1,
            }
            out_f.write(json.dumps(out_record, ensure_ascii=False) + "\n")

            percent = (idx + 1) / total * 100
            print(
                f"[{idx + 1}/{total} {percent:.1f}%] "
                f"ROUGE-L F1: {rouge_f1:.4f} | "
                f"Q: {truncate_text(question)}"
            )
            if (idx + 1) % 50 == 0:
                batch_avg = statistics.mean(batch_scores)
                print(f"Average ROUGE-L F1 (last 50): {batch_avg:.4f}")
                batch_scores = []

    if rouge_scores:
        avg = statistics.mean(rouge_scores)
        print(f"Average ROUGE-L F1: {avg:.4f} (n={len(rouge_scores)})")


if __name__ == "__main__":
    main()
