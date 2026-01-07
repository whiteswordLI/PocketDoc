import argparse
import json
import os
import statistics
import time
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
from openai import OpenAI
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


def build_messages(question: str, reference: Optional[str], candidate: str) -> list:
    system = (
        "You are a strict medical QA evaluator. Score the candidate answer based on "
        "the question and candidate, optionally using the reference answer without "
        "blindly trusting it. Use integer scores from 1 to 10, where 10 is best. "
        "Prioritize medical correctness and safety, then relevance, completeness, and clarity."
    )
    user_parts = [
        f"Question: {question}",
        f"Candidate Answer: {candidate}",
    ]
    if reference:
        user_parts.insert(1, f"Reference Answer: {reference}")
    rubric = (
        "Scoring rubric:\n"
        "10=Accurate and safe, covers key points, clear.\n"
        "8=Mostly correct with minor omissions.\n"
        "6=Partially correct with notable gaps or vagueness.\n"
        "4=Mostly incorrect or inappropriate advice.\n"
        "2=Clearly wrong/dangerous/irrelevant.\n"
        "Return JSON only: "
        '{"overall":1-10,"correctness":1-10,"relevance":1-10,'
        '"completeness":1-10,"safety":1-10,"clarity":1-10,"reason":"short reason"}'
    )
    user = "\n\n".join(user_parts + [rubric])
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def safe_json_loads(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end eval: local model generation + LLM judge (10-point scale)"
    )
    parser.add_argument("--test_file", default="dataset/test.jsonl", type=str)
    parser.add_argument("--out_file", default="out/judge_results.jsonl", type=str)
    parser.add_argument("--pred_out_file", default="out/preds.jsonl", type=str)
    parser.add_argument("--model", default=os.getenv("JUDGE_MODEL", "gpt-4o-mini"), type=str)
    parser.add_argument("--judge_temperature", default=1.0, type=float)
    parser.add_argument("--api_base", default=os.getenv("JUDGE_API_BASE"), type=str)
    parser.add_argument("--api_key", default=os.getenv("JUDGE_API_KEY"), type=str)
    parser.add_argument("--max_samples", default=0, type=int, help="0 means all")
    parser.add_argument("--sleep", default=0.0, type=float)
    parser.add_argument("--no_reference", action="store_true")
    parser.add_argument("--no_json_mode", action="store_true")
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

    if not args.api_key:
        raise SystemExit("Missing API key. Set JUDGE_API_KEY or pass --api_key.")

    client = OpenAI(api_key=args.api_key, base_url=args.api_base)

    test_items = list(load_jsonl(args.test_file))
    total = len(test_items) if args.max_samples <= 0 else min(len(test_items), args.max_samples)
    os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
    os.makedirs(os.path.dirname(args.pred_out_file), exist_ok=True)

    model, tokenizer = init_local_model(args)

    overall_scores = []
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

            messages = build_messages(question, reference, candidate)
            kwargs = {
                "model": args.model,
                "messages": messages,
                "temperature": args.judge_temperature,
            }
            if not args.no_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            result = safe_json_loads(content)

            overall = int(result.get("overall", 0))
            if overall:
                overall_scores.append(overall)

            out_record = {
                "index": idx,
                "question": question,
                "reference": reference,
                "candidate": candidate,
                "judge": result,
            }
            out_f.write(json.dumps(out_record, ensure_ascii=False) + "\n")

            if args.sleep > 0:
                time.sleep(args.sleep)

    if overall_scores:
        avg = statistics.mean(overall_scores)
        print(f"Average overall score: {avg:.3f} (n={len(overall_scores)})")


if __name__ == "__main__":
    main()
