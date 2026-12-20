"""
Generate evaluation samples for one model (GPU; made for Colab).

Every model gets the same held-out prompts (data/eval_prompts.jsonl), the same
number of samples and the same sampling settings. Output is JSONL, one sample
per line, so scoring can happen later on a laptop.

    python scripts/generate_eval.py --label v2.1 --base TucanoBR/Tucano-1b1-Instruct \
        --adapter bsana1/arrodeio-tucano-cordel-lora --out samples.jsonl
"""

import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from templates import ensure_chat_template

PROMPTS = os.path.join(os.path.dirname(__file__), "..", "data", "eval_prompts.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True, help="JSONL file, appended to")
    ap.add_argument("--n", type=int, default=3, help="samples per prompt")
    ap.add_argument("--settings", default="0.7:1.2,0.7:1.05",
                    help="comma list of temperature:repetition_penalty; the first is the headline one")
    a = ap.parse_args()

    tok = ensure_chat_template(AutoTokenizer.from_pretrained(a.base))
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    prompts = [json.loads(l) for l in open(PROMPTS, encoding="utf-8") if l.strip()]

    with open(a.out, "a", encoding="utf-8") as f:
        for setting in a.settings.split(","):
            temp, rep = (float(v) for v in setting.split(":"))
            torch.manual_seed(1337)
            for i, row in enumerate(prompts):
                enc = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                              tokenize=True, add_generation_prompt=True,
                                              return_tensors="pt")
                ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).to("cuda")
                with torch.no_grad():
                    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                         max_new_tokens=200, do_sample=True, temperature=temp,
                                         top_k=50, repetition_penalty=rep,
                                         num_return_sequences=a.n, pad_token_id=tok.eos_token_id)
                for k in range(a.n):
                    new = out[k][ids.shape[1]:]
                    f.write(json.dumps({
                        "model": a.label, "setting": setting, "prompt_id": i, "kind": row["kind"],
                        "prompt": row["prompt"], "sample": k,
                        "hit_limit": tok.eos_token_id not in new.tolist(),
                        "text": tok.decode(new, skip_special_tokens=True).strip(),
                    }, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{a.label} {setting} {i + 1}/{len(prompts)}", flush=True)


if __name__ == "__main__":
    main()
