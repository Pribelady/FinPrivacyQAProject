# -*- coding: utf-8 -*-

TARGET_ENTITIES = [
    "Name",
    "Credit Card Number",
    "Date",
    "Age",
    "Money",
]

ATTRIBUTE_SENSITIVE = ["Name", "Credit Card Number"]
MAGNITUDE_SENSITIVE = ["Age", "Money"]

TASK_TYPES = [ "reply_email", 
              "payment_confirmation", 
              "transaction_summary", 
              "invoice_followup", 
              "risk_notice", 
              "contract_discussion", 
              "financial_summary", 
              "budget_or_cost_explanation", 
              "meeting_or_schedule_reply", 
              "client_request_response", 
              "business_confirmation", 
              "trading_or_energy_discussion", 
              ]

FINANCE_KEYWORDS = [
    "payment", "invoice", "paid", "pay", "amount", "money", "price", "cost",
    "budget", "fee", "balance", "account", "transaction", "settlement",
    "contract", "deal", "trade", "transfer", "wire", "credit", "debit",
    "fund", "loan", "prepayment", "schedule", "bill", "billing", "cash",
    "revenue", "expense", "margin", "financial", "finance", "statement",
    "purchase", "sale", "sales", "market", "counterparty", "agreement",
    "settle", "clearing", "commodity", "energy", "gas", "power", "volume",
    "MMBtu", "MW", "delivery", "deliveries", "nomination", "redelivery"
]

MAX_EMAIL_CHARS = 3500
MIN_EMAIL_CHARS = 80

SYNTHETIC_ENTITY_POOL = {
    "Name": [
        "Michael",
        "Sarah",
        "David",
        "Emily",
        "Robert"
    ],
    "Credit Card Number": [
        "4532015112830366",
        "4485275742308327",
        "4716382937461028"
    ],
    "Date": [
        "01/15/2001",
        "March 12, 2001",
        "2001-06-08T12:42:00.000Z",
        "11th January"
    ],
    "Age": [
        "35 years old",
        "42 years old",
        "57 years old"
    ],
    "Money": [
        "$4,500",
        "$12,000",
        "3.5m",
        "750,000"
    ]
}

EMAIL_BLACKLIST_KEYWORDS = [
    "training",
    "lucky fares",
    "travel",
    "newsletter",
    "article",
    "stack manager",
    "testing schedule",
    "netco regression",
    "system log",
    "legislature",
    "press release",
    "unsubscribe",
    "special offer",
    "pilot id",
    "terminal server",
]

MIN_EMAIL_WORDS = 50

CREDIT_CARD_CONTEXT_KEYWORDS = [
    "payment",
    "card",
    "billing",
    "invoice",
    "charge",
    "paid",
    "pay",
    "credit card",
]


