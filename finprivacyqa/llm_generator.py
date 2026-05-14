import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from finprivacyqa.prompt_templates import FINANCE_CLASSIFY_PROMPT
from finprivacyqa.utils import safe_json_loads
from config import TASK_TYPES

class LocalLlamaGenerator:
    def __init__(
        self,
        model_path: str,
        dtype: str = "float16",
        device_map: str = "auto",
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "auto": "auto",
        }.get(dtype, torch.float16)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": "You are a careful financial QA dataset generator. Always output valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = "\n".join([m["content"] for m in messages]) + "\n"

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        do_sample = self.temperature > 0
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if do_sample else None,
                top_p=self.top_p if do_sample else None,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def classify_financial_email(generator, email_text):

    prompt = FINANCE_CLASSIFY_PROMPT.format(
        email=email_text,
        allowed_task_types=", ".join(TASK_TYPES)
    )

    raw_output = generator.generate(prompt)

    result = safe_json_loads(raw_output)

    if result is None:
        return {
            "is_financial": False,
            "reason": "json_parse_failed",
            "suggested_task_type": None
        }

    return result
    
 