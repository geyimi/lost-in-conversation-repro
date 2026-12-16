"""本地模型适配器：提供与官方 model_openai.py 相同的 generate / generate_json 接口，
使用本地 Qwen2.5-1.5B-Instruct（CPU 推理），从而在无 GPU、无 API key 环境下复现
《LLMs Get Lost in Multi-Turn Conversation》的评测流程。"""

import os
import json
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = os.environ.get("LOCAL_MODEL_DIR", "/workspace/models/qwen2.5-1.5b-instruct")
MAX_NEW_TOKENS = int(os.environ.get("LOCAL_MAX_NEW_TOKENS", "200"))

_tokenizer = None
_model = None


def _get_model():
    global _tokenizer, _model
    if _model is None:
        torch.set_num_threads(max(1, int(os.environ.get("TORCH_THREADS", "5"))))
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
        _model.eval()
    return _tokenizer, _model


def format_messages(messages, variables={}):
    """与官方实现保持一致：把 [[VAR]] 占位符替换进最后一条 user 消息。"""
    last_user_msg = [msg for msg in messages if msg["role"] == "user"][-1]
    for k, v in variables.items():
        key_string = f"[[{k}]]"
        if key_string not in last_user_msg["content"]:
            print(f"[prompt] Key {k} not found in prompt; effectively ignored")
        assert type(v) == str, f"[prompt] Variable {k} is not a string"
        last_user_msg["content"] = last_user_msg["content"].replace(key_string, v)
    keys_still_in_prompt = re.findall(r"\[\[([^\]]+)\]\]", last_user_msg["content"])
    if len(keys_still_in_prompt) > 0:
        print(f"[prompt] The following keys were not replaced: {keys_still_in_prompt}")
    return messages


class LocalModel:
    def generate(self, messages, model="local", timeout=30, max_retries=1,
                 temperature=1.0, is_json=False, return_metadata=False,
                 max_tokens=None, variables={}):
        messages = format_messages(messages, variables)
        tokenizer, mdl = _get_model()

        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt")

        max_new = max_tokens or MAX_NEW_TOKENS
        max_new = min(int(max_new), MAX_NEW_TOKENS)

        do_sample = temperature > 0.01
        gen_kwargs = dict(max_new_tokens=max_new, do_sample=do_sample)
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 0.05)
            gen_kwargs["top_p"] = 0.9

        with torch.no_grad():
            out = mdl.generate(
                inputs.input_ids, attention_mask=inputs.attention_mask, **gen_kwargs
            )

        prompt_tokens = int(inputs.input_ids.shape[1])
        new_tokens = out[0][prompt_tokens:]
        response_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

        # 释放本次前向/生成的临时张量，避免 CPU 内存被反复缓存导致 OOM
        del out, inputs
        import gc
        gc.collect()

        if not return_metadata:
            return response_text

        completion_tokens = int(new_tokens.shape[0])
        return {
            "message": response_text,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens": prompt_tokens,
            "prompt_tokens_cached": 0,
            "completion_tokens": completion_tokens,
            "total_usd": 0.0,
        }

    def generate_json(self, messages, model="local", **kwargs):
        resp = self.generate(messages, model, is_json=True, **kwargs)
        txt = resp["message"] if isinstance(resp, dict) else resp
        if isinstance(resp, dict):
            resp["message"] = self._extract_json(txt)
            return resp
        return self._extract_json(txt)

    def _extract_json(self, txt):
        try:
            return json.loads(txt)
        except Exception:
            m = re.search(r"\{.*\}", txt, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    pass
            return {}


model = LocalModel()
generate = model.generate
generate_json = model.generate_json
