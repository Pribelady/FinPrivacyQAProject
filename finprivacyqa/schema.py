# -*- coding: utf-8 -*-
"""
schema_fixed.py

用于构造 FinPrivacyQA.jsonl 的最终 record，并对 LLM 生成的 QA 做基础质量校验。

核心修复：
1. 不再保存 raw_email / subject / message_id，避免 Enron 结构元数据污染输出。
2. 恢复 task_type 合法性校验。
3. 校验 question 是否依赖至少一个目标实体，而不是只检查 answer。
4. 拒绝 Q/A 中残留邮箱、电话、URL、SSN 等非目标敏感信息。
5. 输出字段采用顶层 question / answer / task_type，方便后续效用评估。
"""

import re
from typing import Any, Dict, List, Optional

from config import ATTRIBUTE_SENSITIVE, MAGNITUDE_SENSITIVE, TASK_TYPES, TARGET_ENTITIES


FORBIDDEN_QA_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "url": re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE),
    "zip_plus4": re.compile(r"\b\d{5}-\d{4}\b"),
}


def _norm_text(x: Any) -> str:
    return " ".join(str(x or "").strip().split())


def _digits_only(x: Any) -> str:
    return re.sub(r"\D", "", str(x or ""))


def _question_mentions_entity(question: str, entities: Dict[str, List[str]]) -> bool:
    """
    判断 question 是否真正引用目标实体。

    注意：后续隐私表征层处理的是 Q，因此这里应检查 question，
    不能因为 answer 中出现实体就放行。
    """
    q = question.lower()

    for entity_type in TARGET_ENTITIES:
        for value in entities.get(entity_type, []) or []:
            if not value:
                continue

            value_str = str(value).strip()
            value_low = value_str.lower()

            # 1. 直接字符串匹配
            if value_low and value_low in q:
                return True

            # 2. 信用卡号：允许只出现 last4，例如 card ending in 1234
            if entity_type == "Credit Card Number":
                digits = _digits_only(value_str)
                if len(digits) >= 4:
                    last4 = digits[-4:]
                    if re.search(rf"\b(?:card|payment card|credit card)?\s*(?:ending|last four|last 4)?\s*(?:in)?\s*{re.escape(last4)}\b", q):
                        return True
                    if last4 in q and any(w in q for w in ["card", "payment", "credit"]):
                        return True

            # 3. 年龄：允许 35 years old / 35-year-old / aged 35
            if entity_type == "Age":
                age_digits = re.findall(r"\d{1,3}", value_str)
                for age in age_digits:
                    if re.search(rf"\b(?:aged\s*)?{age}\s*(?:years?\s*old|yrs?\.?\s*old|year-old)?\b", q):
                        if "age" in q or "aged" in q or "year" in q or "old" in q:
                            return True

            # 4. 金额：允许去掉逗号后的数字匹配，但必须有金额语境
            if entity_type == "Money":
                money_digits = _digits_only(value_str)
                q_digits = _digits_only(question)
                if money_digits and len(money_digits) >= 2 and money_digits in q_digits:
                    if any(w in q for w in ["$", "usd", "dollar", "amount", "payment", "price", "cost", "financing", "invoice"]):
                        return True

    return False


def _contains_forbidden_sensitive(text: str) -> bool:
    return any(p.search(text or "") for p in FORBIDDEN_QA_PATTERNS.values())


def validate_generated_qa(obj: Dict[str, Any], entities: Optional[Dict[str, List[str]]] = None) -> bool:
    """
    验证 LLM 生成的 QA 是否可进入 FinPrivacyQA。

    最关键的约束：
    - task_type 必须合法；
    - question / answer 必须存在且长度合理；
    - question 必须引用至少一个目标实体；
    - Q/A 中不能残留邮箱、电话、URL、SSN 等非目标敏感信息。
    """
    if not isinstance(obj, dict):
        return False

    if obj.get("task_type") not in TASK_TYPES:
        return False

    question = _norm_text(obj.get("question"))
    answer = _norm_text(obj.get("answer"))

    if len(question) < 15 or len(answer) < 20:
        return False

    if _contains_forbidden_sensitive(question) or _contains_forbidden_sensitive(answer):
        return False

    if entities is not None:
        clean_entities = {k: entities.get(k, []) or [] for k in TARGET_ENTITIES}
        if not _question_mentions_entity(question, clean_entities):
            return False

    return True


def build_record(
    sample_id: int,
    message_id: str = None,
    subject: str = None,
    raw_email: str = None,
    filtered_email: str = None,
    entities: dict = None,
    generated: dict = None,
    generation_model: str = None,
):
    """
    Build final JSONL record.

    Compatible with the old build_finprivacyqa.py call signature:
    build_record(sample_id, message_id, subject, raw_email, filtered_email, entities, generated, generation_model)

    But the output intentionally does NOT keep raw_email / subject / message_id
    to avoid structural metadata leakage.
    """
    entities = entities or {}
    generated = generated or {}

    question = (generated.get("question") or "").strip()
    answer = (generated.get("answer") or "").strip()
    task_type = generated.get("task_type")

    return {
        "id": f"finprivacyqa_{sample_id:06d}",
        "source": "sujan-maharjan/enron_email_dataset",
        "filtered_email": (filtered_email or "").strip(),
        "entities": {
            k: entities.get(k, [])
            for k in TARGET_ENTITIES
        },
        "task_type": task_type,
        "question": question,
        "answer": answer,
        "privacy_types": {
            "attribute_sensitive": ATTRIBUTE_SENSITIVE,
            "magnitude_sensitive": MAGNITUDE_SENSITIVE,
        },
        "generation_model": generation_model,
    }
