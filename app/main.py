from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent_tools import TriageResponse
from app.graph_agent import run_langgraph_triage
from app.database import init_db

app = FastAPI(
    title="Support Ticket Triage Agent API",
    description="Webhook endpoint that classifies support tickets, runs tools, stores tickets in SQLite, and returns a structured triage response.",
    version="1.0.0",
)


class TicketWebhookRequest(BaseModel):
    """Incoming payload sent to the POST /ticket webhook."""

    customer_email: str = Field(
        ...,
        min_length=3,
        description="Email address of the customer sending the ticket",
        examples=["ravi@example.com"],
    )
    message: str = Field(
        ...,
        min_length=1,
        description="Support message text from the customer",
        examples=["Where is my refund for order ORD-102?"],
    )
    order_id: str | None = Field(
        default=None,
        description="Optional order ID associated with the request",
        examples=["ORD-102"],
    )

@app.get("/")
def root() -> dict[str, str]:
    """Welcome endpoint so visiting the base URL in a browser is informative."""
    return {
        "service": "Support Ticket Triage Agent API",
        "docs": "/docs",
        "health": "/health",
        "webhook": "POST /ticket",
    }

@app.on_event("startup")
def on_startup() -> None:
    """Ensure SQLite tables and sample seed rows exist when the API starts."""
    init_db()


@app.get("/health")
def health_check() -> dict[str, str]:
    """Simple endpoint to verify the server is running."""
    return {"status": "ok"}


@app.post("/ticket", response_model=TriageResponse)
def handle_ticket_webhook(payload: TicketWebhookRequest) -> TriageResponse:
    """Receive a support ticket via POST webhook and return structured triage output."""
    try:
        return run_langgraph_triage(
            message=payload.message,
            customer_email=payload.customer_email,
            order_id=payload.order_id,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to triage ticket: {exc}",
        ) from exc