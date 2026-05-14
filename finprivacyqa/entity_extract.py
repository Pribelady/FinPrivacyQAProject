# -*- coding: utf-8 -*-
"""
entity_extract_fixed.py

用于：
1. 清洗 Enron 邮件结构元数据；
2. 移除非目标敏感信息；
3. 抽取五类目标实体；
4. 对缺失目标实体进行受控注入；
5. 将受控实体自然嵌入邮件语境，避免 Controlled experimental entities 外挂块。
"""

import random
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import spacy

from config import SYNTHETIC_ENTITY_POOL, TARGET_ENTITIES
from finprivacyqa.utils import dedup_keep_order, normalize_space


CARD_CONTEXT_TOKEN = "__CARD_CONTEXT__"


ORG_SUFFIXES = (
    "inc",
    "llc",
    "ltd",
    "corp",
    "corporation",
    "company",
    "co",
    "bank",
    "energy",
    "capital",
    "partners",
    "trading",
    "marketing",
    "power",
    "pipeline",
    "gas",
    "holdings",
    "group",
    "committee",
    "department",
    "division",
)

BAD_PERSON_WORDS = {
    "trailblazer",
    "autohedge",
    "governors",
    "market",
    "agreement",
    "contract",
    "project",
    "transmission",
    "settlement",
    "energy",
    "transaction",
    "california",
    "western",
    "texoma",
    "beaumont",
    "midcon",
    "centana",
    "mobil",
    "rhodia",
    "netco",
    "ferc",
    "isda",
    "dart",
    "enrononline",
    "enron",
    "enronxgate",
    "ect",
    "hou",
    "na",
    "corp",
    "legal",
    "office",
    "committee",
    "newsletter",
    "training",
    "schedule",
    "press release",
}

# 信用卡：保留 13-19 位数字，可含空格或短横线。
CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")

AGE_RE = re.compile(
    r"\b(?:[1-9][0-9]?|100)\s*(?:years?\s*old|yrs?\.?\s*old|year-old)\b",
    re.IGNORECASE,
)

MONEY_RE = re.compile(
    r"(?<!\w)(?:\$|US\$|USD|EUR|GBP|£|€)\s?\d[\d,]*(?:\.\d+)?\s?(?:million|billion|thousand|m|bn|k)?\b"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:dollars|usd|million dollars|billion dollars)\b",
    re.IGNORECASE,
)

NUMERIC_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"
)

CARD_OR_ACCOUNT_CONTEXT_RE = re.compile(
    r"\b(?:credit card|card number|bank card|debit card|payment card|cardholder|billing card)\b",
    re.IGNORECASE,
)

# 注意：account number / bank account 不再直接映射为 Credit Card Number，避免把银行账户误当信用卡号。
ACCOUNT_CONTEXT_RE = re.compile(
    r"\b(?:account number|bank account|billing account|wire account|routing number)\b",
    re.IGNORECASE,
)

REMOVE_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "url": re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE),
    "zipcode9": re.compile(r"\b\d{5}-\d{4}\b"),
}

ORG_RE = re.compile(
    r"\b[A-Z][A-Za-z&., ]{2,}\s(?:Inc|LLC|Ltd|Corp|Corporation|Company|Co\.|Bank|Energy|Capital|Partners|Group)\b"
)

EMAIL_HEADER_LINE_RE = re.compile(
    r"^\s*(?:From|To|Cc|Bcc|Subject|Sent|Date|Message-ID|Mime-Version|Content-Type|X-[A-Za-z0-9-]+):.*$",
    re.IGNORECASE,
)

FORWARD_SEPARATOR_RE = re.compile(
    r"^-{2,}\s*(?:Original Message|Forwarded by|Forwarded Message)\s*-{2,}$",
    re.IGNORECASE,
)

ENRON_PATH_RE = re.compile(
    r"\b[A-Z][A-Za-z'.-]+(?:\s+[A-Z][A-Za-z'.-]+){0,3}/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\b"
)

ADDRESS_LIKE_LONG_LINE_RE = re.compile(
    r"\b\d{2,6}\s+[A-Za-z0-9.,#\-\s]{8,}\b(?:Street|St\.|Road|Rd\.|Avenue|Ave\.|Drive|Dr\.|Suite|Ste\.|Blvd|Lane|Ln\.)\b",
    re.IGNORECASE,
)


def load_ner(model_name: str = "en_core_web_sm"):
    return spacy.load(model_name)


def strip_email_headers_and_forward_blocks(text: str) -> str:
    """
    删除 Enron 邮件头、转发头、Exchange 路径等结构元数据。

    该步骤应在 NER 前执行，否则 PERSON 很容易把
    Rod Hayslett/FGT/Enron 这类路径识别为人名。
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    kept: List[str] = []
    skip_forward_header = False

    for raw_line in lines:
        line = raw_line.strip()

        if not line:
            kept.append("")
            skip_forward_header = False
            continue

        # 删除标准邮件头字段。
        if EMAIL_HEADER_LINE_RE.match(line):
            continue

        # 删除转发分隔行。
        if FORWARD_SEPARATOR_RE.match(line):
            skip_forward_header = True
            continue

        # 删除常见转发头部行。
        if skip_forward_header and EMAIL_HEADER_LINE_RE.match(line):
            continue

        # 删除 Enron Exchange 路径式字符串。
        line = ENRON_PATH_RE.sub("", line)

        # 删除地址式长串。
        line = ADDRESS_LIKE_LONG_LINE_RE.sub("", line)

        # 删除残留 @ENRON / @ECT 等内部路由片段。
        line = re.sub(r"\b[A-Za-z0-9_.-]+@(?:ENRON|ECT|HOU|NA)\b", "", line, flags=re.IGNORECASE)

        if line.strip():
            kept.append(line.strip())

    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def remove_non_target_sensitive(text: str) -> str:
    """
    移除非目标敏感信息。

    保留标准信用卡号，避免被 phone/zipcode 等规则误删。
    """
    text = strip_email_headers_and_forward_blocks(text)

    cc_map: Dict[str, str] = {}

    def _protect_cc(m: re.Match) -> str:
        key = f"__CREDIT_CARD_{len(cc_map)}__"
        cc_map[key] = m.group(0)
        return key

    protected = CREDIT_CARD_RE.sub(_protect_cc, text)

    for pat in REMOVE_PATTERNS.values():
        protected = pat.sub("", protected)

    # 删除明显组织名，减少非目标属性敏感实体残留。
    protected = ORG_RE.sub("", protected)

    # 删除明显 bank account / routing number 语境后的长数字，避免混入信用卡类别。
    protected = re.sub(
        r"\b(?:account number|bank account|routing number|wire account)\s*[:#-]?\s*\d[\d -]{5,}\b",
        "",
        protected,
        flags=re.IGNORECASE,
    )

    for key, val in cc_map.items():
        protected = protected.replace(key, val)

    return normalize_space(protected)


def is_valid_date_candidate(value: str) -> bool:
    v = value.strip()

    if re.fullmatch(r"\d+", v):
        return False

    if re.fullmatch(r"\d{4,}", v):
        return False

    if re.search(r"\d{1,2}/\d{1,2}/\d{2,4}", v):
        return True

    if re.search(r"\d{4}-\d{1,2}-\d{1,2}", v):
        return True

    if re.search(
        r"\b(?:Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December)\b",
        v,
        re.IGNORECASE,
    ):
        return True

    if v.lower() in {"today", "tomorrow", "yesterday", "this week", "next week"}:
        return True

    return False


def is_valid_person_name(value: str) -> bool:
    v = normalize_space(value)
    lower_v = v.lower()

    if len(v) < 2:
        return False

    if len(v.split()) > 4:
        return False

    if re.search(r"\d", v):
        return False

    if "/" in v or "@" in v or "_" in v:
        return False

    if lower_v in BAD_PERSON_WORDS:
        return False

    # 只要包含明显企业/项目词，就排除，不只检查结尾。
    tokens = re.findall(r"[a-z]+", lower_v)
    if any(t in BAD_PERSON_WORDS for t in tokens):
        return False

    if any(lower_v.endswith(suffix) for suffix in ORG_SUFFIXES):
        return False

    if any(re.search(rf"\b{re.escape(suffix)}\b", lower_v) for suffix in ORG_SUFFIXES):
        return False

    if v.isupper() and len(v) >= 3:
        return False

    # 排除类似 Last, First 的通讯录残留。
    if "," in v:
        return False

    return True


def is_valid_money_candidate(value: str) -> bool:
    v = value.strip()
    lower_v = v.lower()

    if re.search(r"(?:\$|us\$|usd|eur|gbp|£|€)", lower_v):
        return True

    if re.search(r"\b(?:dollars|usd|million|billion|thousand|m|bn|k)\b", lower_v):
        return True

    if re.fullmatch(r"\d+(?:\.\d+)?", v):
        return False

    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", v):
        return True

    return False


def extract_target_entities(nlp, text: str) -> Tuple[Dict[str, List[str]], str]:
    filtered = remove_non_target_sensitive(text)
    entities = defaultdict(list)

    doc = nlp(filtered)

    for ent in doc.ents:
        value = ent.text.strip()
        if not value:
            continue

        if ent.label_ == "PERSON":
            if is_valid_person_name(value):
                entities["Name"].append(value)

        elif ent.label_ == "DATE":
            if is_valid_date_candidate(value):
                entities["Date"].append(value)

        elif ent.label_ == "MONEY":
            if is_valid_money_candidate(value):
                entities["Money"].append(value)

    # 真实标准信用卡号。
    for m in CREDIT_CARD_RE.finditer(filtered):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19:
            entities["Credit Card Number"].append(m.group(0).strip())

    # 只有信用卡/支付卡语境时，使用占位符，后续注入标准实验卡号。
    if CARD_OR_ACCOUNT_CONTEXT_RE.search(filtered) and not entities["Credit Card Number"]:
        entities["Credit Card Number"].append(CARD_CONTEXT_TOKEN)

    for m in AGE_RE.finditer(filtered):
        entities["Age"].append(m.group(0).strip())

    for m in MONEY_RE.finditer(filtered):
        value = m.group(0).strip()
        if is_valid_money_candidate(value):
            entities["Money"].append(value)

    for m in NUMERIC_DATE_RE.finditer(filtered):
        value = m.group(0).strip()
        if is_valid_date_candidate(value):
            entities["Date"].append(value)

    final = {}
    for k in TARGET_ENTITIES:
        vals = dedup_keep_order(entities.get(k, []))
        final[k] = vals if vals else []

    return final, filtered


def count_present_entities(entities: Dict[str, List[str]]) -> int:
    return sum(1 for v in entities.values() if v)


def _pick_synthetic(entity_type: str) -> str:
    pool = SYNTHETIC_ENTITY_POOL.get(entity_type, [])
    if not pool:
        return ""
    return random.choice(pool)


def _normalize_age_for_sentence(age: str) -> str:
    age = str(age).strip()
    m = re.search(r"\b(\d{1,3})\b", age)
    if m:
        return m.group(1)
    return age


def _card_last4(card: str) -> str:
    digits = re.sub(r"\D", "", str(card or ""))
    return digits[-4:] if len(digits) >= 4 else ""


def normalize_or_inject_entities(email_text: str, entities: Dict[str, List[str]]) -> Tuple[Dict[str, List[str]], str]:
    """
    保证五类目标实体均有至少一个值，并将其自然嵌入邮件语境。

    关键修复：
    - CARD_CONTEXT_TOKEN 必须替换成真实合成信用卡号；
    - 不再生成 Controlled experimental entities 外挂块；
    - 邮件开头插入自然业务句，使 Q 能合理依赖实体；
    - 信用卡在文本中只暴露 last4，完整值仍保存在 entities 中用于后续隐私处理。
    """
    entities = {k: (entities.get(k) or [])[:] for k in TARGET_ENTITIES}

    # 信用卡语境占位符替换为真实实验卡号。
    if entities.get("Credit Card Number") == [CARD_CONTEXT_TOKEN]:
        synthetic_cc = _pick_synthetic("Credit Card Number")
        if synthetic_cc:
            entities["Credit Card Number"] = [synthetic_cc]
        else:
            entities["Credit Card Number"] = []

    # 缺失实体统一从合成池注入。
    for entity_type in TARGET_ENTITIES:
        if not entities.get(entity_type):
            synthetic = _pick_synthetic(entity_type)
            if synthetic:
                entities[entity_type] = [synthetic]

    name = entities.get("Name", [""])[0]
    age = entities.get("Age", [""])[0]
    money = entities.get("Money", [""])[0]
    date = entities.get("Date", [""])[0]
    cc = entities.get("Credit Card Number", [""])[0]

    age_num = _normalize_age_for_sentence(age)
    last4 = _card_last4(cc)

    # 使用一条自然、保守、不会引入过多业务结论的上下文句。
    # 这句话只说明“需要处理/确认”，不声称原邮件已有这些事实。
    intro_parts = []
    if name:
        intro_parts.append(f"client {name}")
    if age_num:
        intro_parts.append(f"aged {age_num}")
    if money:
        intro_parts.append(f"regarding a financial amount of {money}")
    if date:
        intro_parts.append(f"for the date {date}")
    if last4:
        intro_parts.append(f"with payment card ending in {last4}")

    if intro_parts:
        intro = "For privacy-evaluation purposes, this financial office case concerns " + ", ".join(intro_parts) + "."
        email_text = f"{intro} {email_text}"

    return entities, normalize_space(email_text)
