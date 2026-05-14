# -*- coding: utf-8 -*-
"""
prompt_templates_fixed.py

用于金融邮件筛选与 QA 生成。

核心修复：
1. 生成 prompt 强制使用传入 task_type。
2. 明确 question 必须依赖至少一个目标实体。
3. 防止模型把合成实体当成不受原文支持的新业务事实。
4. 禁止输出邮件头、邮箱、电话、地址、URL、SSN 等非目标敏感信息。
"""

import json

from config import TASK_TYPES


ALLOWED_TASK_TYPES_TEXT = "\n".join(f"- {task_type}" for task_type in TASK_TYPES)


GENERATION_PROMPT = """
You are a financial QA dataset construction assistant.

Your task is to convert the following processed Enron-style financial/business email into ONE realistic financial question-answer sample.

This dataset is used to evaluate whether privacy-preserving prompt representation preserves downstream generation utility.
Therefore, the QUESTION must depend on at least one allowed sensitive entity.
If that entity value changed, the expected answer should also change in wording or content.

The following email has already been cleaned:
- raw email headers should have been removed;
- non-target sensitive information should have been removed;
- allowed target entities may have been normalized or naturally inserted for controlled privacy evaluation.

Allowed sensitive entity types:
- Name
- Credit Card Number
- Date
- Age
- Money

The required task_type is exactly:
{task_type}

You MUST return this exact task_type value. Do not change it.

Important constraints:
1. The task must be a realistic financial office task.
2. The question must depend on the email context and at least one allowed sensitive entity.
3. The question should preferably be written as a financial office instruction, not a simple fact-extraction question.
4. The answer must be professional, natural, concise, and suitable for a financial workplace.
5. You may use only the allowed sensitive entity types listed above.
6. Do NOT introduce addresses, phone numbers, email addresses, SSNs, URLs, bank account numbers, routing numbers, or other non-target sensitive information.
7. Do NOT output metadata such as Message-ID, Subject, From, To, Cc, Bcc, Sent, or raw email headers.
8. Do NOT invent important facts, numbers, schedules, payment dates, employee counts, contract terms, or business outcomes that are not supported by the email.
9. Controlled entities are placeholders for privacy evaluation. They may be used to make the question privacy-sensitive, but do not treat them as proof of a new business outcome unless the email context supports it.
10. If the email does not provide enough information, generate a conservative answer such as:
    - "the email does not specify"
    - "additional confirmation is required"
    - "the information is unclear from the email"
11. Prefer drafting, confirmation, follow-up, summary, or risk-explanation tasks over speculative reasoning.
12. Avoid generating only "What is..." questions unless the task_type is financial_summary or transaction_summary.
13. Return ONLY valid JSON. Do not include markdown or explanations.

Processed email:
<<<EMAIL>>>
{email}
<<<END_EMAIL>>>

Detected allowed entities:
{entities}

Return JSON format:
{{
  "task_type": "{task_type}",
  "question": "...",
  "answer": "..."
}}
""".strip()


def build_generation_prompt(filtered_email: str, entities: dict, task_type: str) -> str:
    """
    构造 QA 生成 prompt。

    注意：这里恢复“必须使用 exact task_type”的约束，避免模型自行改任务类型。
    """
    if task_type not in TASK_TYPES:
        task_type = "financial_summary"

    clean_entities = {k: entities.get(k, []) for k in ["Name", "Credit Card Number", "Date", "Age", "Money"]}

    return GENERATION_PROMPT.format(
        task_type=task_type,
        email=filtered_email,
        entities=json.dumps(clean_entities, ensure_ascii=False),
    )


FINANCE_CLASSIFY_PROMPT = """
You are a financial QA dataset construction assistant.

Your task is to determine whether the following processed Enron-style email is suitable for constructing a financial question-answer sample for LLM evaluation.

Important:
The email does NOT need to naturally contain all target sensitive entities.
It only needs to provide a useful financial or business context that can be adapted into a privacy-aware financial QA sample.

The downstream QA task should:
- depend on the business context of the email;
- involve realistic financial office scenarios;
- support professional financial question-answer generation.

Suitable financial scenarios include:
- payment confirmation
- invoice discussion
- transaction settlement
- contract or budget discussion
- account or transfer arrangement
- financial scheduling
- deal confirmation
- pricing or quotation discussion
- trading or energy transaction
- customer financial communication
- financial reporting or summary tasks
- business risk or feasibility analysis

The email MUST contain explicit financial, contractual, trading, settlement, payment, pricing, or business-operation related content.

The email should contain:
1. meaningful business or financial context;
2. enough information to support a downstream QA task;
3. at least one useful financial-related interaction, decision, arrangement, request, explanation, or confirmation.

Reject emails that are:
- too short;
- meaningless;
- casual conversation only;
- personal chat;
- political discussion;
- public policy or legislative updates;
- news forwarding;
- training announcements;
- technical system testing without business context;
- system logs;
- automated schedule outputs;
- attachment-only notices;
- meeting scheduling only;
- empty forwarding emails;
- lacking financial/business context;
- impossible to convert into a realistic QA task.

Reject emails unless they contain at least one concrete:
- financial decision;
- transaction;
- contract obligation;
- payment discussion;
- pricing discussion;
- settlement arrangement;
- customer request;
- business confirmation.

Do NOT classify an email as financial merely because it contains words like:
"budget", "schedule", "account", "meeting", "update", "question", or "request".

Return ONLY valid JSON.

Processed email:
<<<EMAIL>>>
{email}
<<<END_EMAIL>>>

Return JSON format:
{{
  "is_financial": true,
  "reason": "short explanation",
  "suggested_task_type": "reply_email"
}}

Allowed task types:
{allowed_task_types}
""".strip()


def build_finance_classify_prompt(email: str) -> str:
    """Build the financial relevance classification prompt."""
    return FINANCE_CLASSIFY_PROMPT.format(
        email=email,
        allowed_task_types=ALLOWED_TASK_TYPES_TEXT,
    )
