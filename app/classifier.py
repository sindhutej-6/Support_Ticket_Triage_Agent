import os
from dotenv import load_dotenv
from groq import Groq

# Load variables from .env into environment
load_dotenv()

# Initialize Groq client using GROQ_API_KEY from .env
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Fast, free-tier friendly model on Groq
MODEL_NAME = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """
You are a customer support ticket triage assistant.
Classify the incoming customer message into:
- category: one of "billing", "bug", or "general"
- priority: one of "low", "medium", or "high"

Rules:
- "billing": payments, refunds, invoices, double charges, subscription plans.
- "bug": app crashes, errors, broken features, login failures.
- "general": how-to questions, feature requests, account info, feedback.
- "high" priority: urgent service outage, payment loss/double charge, locked out of account.
- "medium" priority: non-critical bug or billing question with a workaround.
- "low" priority: general questions, feedback, minor cosmetic issues.

Reply clearly with the category, priority, and a short reason.
"""


def classify_ticket(message: str) -> str:
    """Send a support ticket message to Groq and return the classification text."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,  # Deterministic output for classification
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Customer message:\n{message}"},
        ],
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    sample_tickets = [
        "I was charged twice for my subscription this morning! Please refund immediately.",
        "The export button throws a 500 error whenever I download a CSV.",
        "Hi, do you offer a student discount on annual plans?",
    ]

    for ticket in sample_tickets:
        print("-" * 50)
        print("TICKET:", ticket)
        print("RESULT:\n", classify_ticket(ticket))