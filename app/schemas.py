import json
import os
from typing import Literal
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Keep the active model ID you confirmed in Stage 2
MODEL_NAME = "openai/gpt-oss-20b"


class TicketClassification(BaseModel):
    """Strict schema for classifying a support ticket."""

    category: Literal["billing", "bug", "general"] = Field(
        description="Ticket domain: billing, bug, or general"
    )
    priority: Literal["low", "medium", "high"] = Field(
        description="Urgency level: low, medium, or high"
    )
    reason: str = Field(
        description="One concise sentence explaining the classification"
    )


SYSTEM_PROMPT = """
You are a customer support ticket triage assistant.
Analyze the customer message and return ONLY a valid JSON object matching this structure:
{
  "category": "billing" | "bug" | "general",
  "priority": "low" | "medium" | "high",
  "reason": "short explanation"
}

Classification rules:
- category:
  - "billing": charges, double billing, refunds, invoices, payment failures, subscriptions.
  - "bug": crashes, errors, broken features, login failures, data not loading.
  - "general": questions, how-to help, feature requests, general info.
- priority:
  - "high": payment loss/double charge, service outage, locked account, urgent data issue.
  - "medium": partial bug or billing issue with a workaround.
  - "low": general questions, minor suggestions, non-urgent requests.

Do not wrap the JSON in markdown fences or add extra commentary outside the JSON object.
"""


def classify_ticket_structured(message: str) -> TicketClassification:
    """Classify a support message and validate the output with Pydantic."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Customer message:\n{message}"},
        ],
    )

    raw_content = response.choices[0].message.content
    data = json.loads(raw_content)
    return TicketClassification.model_validate(data)


if __name__ == "__main__":
    test_messages = [
        "My credit card was charged twice today for order #901. Please help!",
        "App crashes whenever I click Settings on mobile.",
        "Can I change my account email address later?",
    ]

    for msg in test_messages:
        try:
            result = classify_ticket_structured(msg)
            print("-" * 50)
            print("Message :", msg)
            print("Category:", result.category)
            print("Priority:", result.priority)
            print("Reason  :", result.reason)
            print("As JSON :", result.model_dump_json())
        except (json.JSONDecodeError, ValidationError) as err:
            print("Validation/JSON error:", err)