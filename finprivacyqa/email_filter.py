# -*- coding: utf-8 -*-
import re
from typing import List

from config import FINANCE_KEYWORDS, MAX_EMAIL_CHARS, MIN_EMAIL_CHARS,EMAIL_BLACKLIST_KEYWORDS, MIN_EMAIL_WORDS
from finprivacyqa.utils import normalize_space, truncate_text







FORWARD_SPLIT_PATTERNS = [
    r"-+\s*Forwarded by .*?-+",
    r"-+\s*Original Message\s*-+",
    r"From:\s+.*?Sent:\s+.*?To:\s+.*?Subject:",
]




def clean_enron_email(subject: str, message: str) -> str:
    subject = "" if subject is None else str(subject)
    message = "" if message is None else str(message)
    text = f"Subject: {subject}\n\n{message}".strip()
    text = re.sub(r"\s+", " ", text)
    text = normalize_space(text)
    text = truncate_text(text, MAX_EMAIL_CHARS)
    return text


def is_financial_email(text: str, keywords: List[str] = None) -> bool:
    keywords = keywords or FINANCE_KEYWORDS
    low = text.lower()
    return any(k.lower() in low for k in keywords)


def is_valid_email_text(text: str) -> bool:
    if not text:
        return False
    if len(text) < MIN_EMAIL_CHARS:
        return False
    # 太多转发头、乱码或只有签名的样本先跳过
    alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)
    if alpha_ratio < 0.35:
        return False
    return True


def has_blacklist_keyword(text: str) -> bool:
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in EMAIL_BLACKLIST_KEYWORDS)


def has_enough_information(text: str) -> bool:
    return len(text.split()) >= MIN_EMAIL_WORDS

