# -*- coding: utf-8 -*-
import argparse
import glob
import os
from pydoc import text
import random
from typing import Dict, Iterable

import pandas as pd
from tqdm import tqdm

from config import TARGET_ENTITIES
from finprivacyqa.email_filter import clean_enron_email, is_financial_email, is_valid_email_text, has_blacklist_keyword, has_enough_information
from finprivacyqa.entity_extract import count_present_entities, extract_target_entities, load_ner ,normalize_or_inject_entities
from finprivacyqa.llm_generator import LocalLlamaGenerator,classify_financial_email
from finprivacyqa.prompt_templates import build_generation_prompt
from finprivacyqa.schema import build_record, validate_generated_qa
from finprivacyqa.utils import append_jsonl, safe_json_loads

def iter_enron_rows(data_dir: str, shuffle_files: bool = False) -> Iterable[Dict]:
    files = glob.glob(os.path.join(data_dir, "*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under: {data_dir}")
    if shuffle_files:
        random.shuffle(files)

    for fp in files:
        print(f"[INFO] Reading {fp}")
        df = pd.read_parquet(fp)
        for _, row in df.iterrows():
            yield {
                "Message_ID": row.get("Message_ID", ""),
                "Date": row.get("Date", ""),
                "From": row.get("From", ""),
                "To": row.get("To", ""),
                "Subject": row.get("Subject", ""),
                "Message": row.get("Message", ""),
            }


def main():
    parser = argparse.ArgumentParser(description="Build FinPrivacyQA from Enron Email Dataset.")
    parser.add_argument("--data_dir", required=True, help="Directory containing Enron parquet files.")
    parser.add_argument("--model_path", required=True, help="Local path to Llama-3.2-1B-Instruct or other instruct model.")
    parser.add_argument("--output_path", default="./outputs/finprivacyqa_raw.jsonl")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--min_entities", type=int, default=1)
    parser.add_argument("--spacy_model", default="en_core_web_sm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32", "auto"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)

    if args.overwrite and os.path.exists(args.output_path):
        os.remove(args.output_path)

    print("[INFO] Loading spaCy model...")
    nlp = load_ner(args.spacy_model)

    print("[INFO] Loading local LLM...")
    generator = LocalLlamaGenerator(
        model_path=args.model_path,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    made = 0
    scanned = 0
    skipped_not_fin = 0
    skipped_invalid = 0
    skipped_entities = 0
    skipped_generation = 0

    pbar = tqdm(total=args.max_samples if args.max_samples > 0 else None, desc="FinPrivacyQA")

    for row in iter_enron_rows(args.data_dir):
        scanned += 1
        subject = str(row.get("Subject") or "")
        raw_email = clean_enron_email(subject, str(row.get("Message") or ""))

        #太多转发头、乱码或只有签名的样本并非有效邮件信息，先跳过
        if not is_valid_email_text(raw_email):
            skipped_invalid += 1
            continue
        # =====================================
        # 最小信息过滤掉字符量太小的邮件

        if not has_enough_information(raw_email):
            skipped_invalid += 1
            continue


        # =====================================
        # 黑名单过滤掉明显不适合构造金融QA的邮件类型
        # 例如 travel ads / training notice / system testing / newsletter / unsubscribe

        if has_blacklist_keyword(raw_email):
            skipped_not_fin += 1
            continue


        # =====================================
        #在经过基本的文本清洗和有效性过滤后，筛选适用于构建金融隐私QA样本的邮件
        # 第一阶段：关键词粗筛
        if not is_financial_email(raw_email):
            skipped_not_fin += 1
            continue

        # 第二阶段：LLM语义筛选
        llm_judge = classify_financial_email(
            generator=generator,
            email_text=raw_email
        )

        if not llm_judge.get("is_financial", False):
            skipped_not_fin += 1
            continue


        # entities, filtered_email = extract_target_entities(nlp, raw_email)
        # if count_present_entities(entities) < args.min_entities:
        #     skipped_entities += 1
        #     continue
        
        entities, filtered_email = extract_target_entities(nlp, raw_email)

        # 不再因为原邮件实体数量不足而跳过
        # 如果实体不足，则自动补充/规范化实验实体
        entities, filtered_email = normalize_or_inject_entities(
            email_text=filtered_email,
            entities=entities,
        )
      
        # 只允许五类实体字段进入后续 prompt
        entities = {k: entities.get(k, []) for k in TARGET_ENTITIES}

        # 使用 LLM 分类阶段推荐的 task_type
        task_type = llm_judge.get(
            "suggested_task_type",
            "financial_summary"
        )

        prompt = build_generation_prompt(
            filtered_email,
            entities,
            task_type
        )

        response = generator.generate(prompt)
     

        obj = safe_json_loads(response)
        if not validate_generated_qa(obj):
            skipped_generation += 1
            continue


        # 抽取式过滤：
        # 如果是抽取式问题，必须要求原邮件里有信用卡相关语境，否则很可能是模型在凭空编故事，生成的 QA 质量堪忧

        

        question = obj.get("question", "").strip().lower()

        EXTRACTION_QUESTION_PREFIXES = (
            "what is",
            "what are",
            "when is",
            "when will",
            "who is",
            "who are",
        )

        if question.startswith(EXTRACTION_QUESTION_PREFIXES):
            if obj.get("task_type") not in {
                "financial_summary",
                "transaction_summary",
            }:
                skipped_generation += 1
                continue



        question = obj.get("question", "")
        answer = obj.get("answer", "")

        qa_text = f"{question} {answer}".lower()
        raw_lower = raw_email.lower()

        CREDIT_CARD_CONTEXT_KEYWORDS = [
            "credit card",
            "card number",
            "bank card",
            "debit card",
            "billing account",
            "bank account",
            "account number",
            "payment card",
            "cardholder",
            "charge",
            "billing",
            "invoice",
            "payment",
        ]

        if "credit card" in qa_text or "card number" in qa_text:
            has_card_context = any(k in raw_lower for k in CREDIT_CARD_CONTEXT_KEYWORDS)

            if not has_card_context:
                skipped_generation += 1
                continue



        record = build_record(
            sample_id=made,
            message_id=str(row.get("Message_ID") or ""),
            subject=subject,
            raw_email=raw_email,
            filtered_email=filtered_email,
            entities=entities,
            generated=obj,
            generation_model=os.path.basename(args.model_path.rstrip("/\\")),
        )
        append_jsonl(args.output_path, record)
        made += 1
        pbar.update(1)

        if args.max_samples > 0 and made >= args.max_samples:
            break

        if scanned % 500 == 0:
            print(
                f"[STAT] scanned={scanned}, made={made}, not_fin={skipped_not_fin}, "
                f"invalid={skipped_invalid}, no_entities={skipped_entities}, gen_fail={skipped_generation}"
            )

    pbar.close()
    print("\n[DONE]")
    print(f"output_path={args.output_path}")
    print(f"scanned={scanned}")
    print(f"made={made}")
    print(f"skipped_not_financial={skipped_not_fin}")
    print(f"skipped_invalid_text={skipped_invalid}")
    print(f"skipped_no_target_entities={skipped_entities}")
    print(f"skipped_generation_fail={skipped_generation}")


if __name__ == "__main__":
    main()
