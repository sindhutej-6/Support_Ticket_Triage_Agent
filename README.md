
# Support Ticket Triage Agent

An AI-powered support ticket triage backend built with **FastAPI**, **LangGraph**, **Pydantic**, **SQLite**, and the **Groq API** free tier.

It receives customer support messages through a `POST /ticket` webhook, classifies their category and priority, looks up order and FAQ data, enforces basic prompt-injection and data-leakage safeguards, saves tickets to SQLite, and returns structured JSON responses.

## Architecture Flow

1. **Webhook (`POST /ticket`)**
   - Validates incoming payload using Pydantic.
   - Accepts `customer_email`, `message`, and optional `order_id`.

2. **LangGraph StateGraph (`classify → tools → draft_and_save`)**

   - **Classify:**
     - Determines `category` (`billing` | `bug` | `general`).
     - Determines `priority` (`low` | `medium` | `high`).
     - Identifies potential security risks using `safety_flagged`.

   - **Tools:**
     - Queries SQLite `orders` (`ORD-*`) and `faq` tables.
     - Uses parameterized SQL queries for safer database operations.

   - **Draft & Save:**
     - Generates a policy-safe `draft_reply`.
     - Saves the ticket in the SQLite `tickets` table.

3. **Structured Output**
   - Returns `category`, `priority`, `draft_reply`, and `ticket_id` as structured JSON.

## Project Structure

```text
app/
├── classifier.py      # Initial classification script
├── schemas.py         # Pydantic structured output schema
├── database.py        # SQLite schema (orders, faq, tickets) and queries
├── agent_tools.py     # Tool-calling loop and TriageResponse model
├── graph_agent.py     # LangGraph StateGraph workflow
└── main.py            # FastAPI webhook app (/health, POST /ticket)

tests/
├── eval_dataset.py    # 16 evaluation tickets + 2 safety prompt-injection cases
├── run_eval.py        # Accuracy and safety evaluation runner
└── test_agent.py      # Pytest unit, safety, and API endpoint tests

.github/
└── workflows/
    └── ci.yml         # GitHub Actions automated test workflow
```

## Prerequisites

- Python 3.10+
- Groq API key
- Git (optional)

## Local Setup (Windows PowerShell)

### 1. Clone the Repository

```powershell
git clone <your-repository-url>
cd <your-project-folder>
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

**Note:** Keep your `.env` file private. Never commit API keys or other sensitive credentials to GitHub.

## Running the Application

Start the FastAPI development server:

```powershell
uvicorn app.main:app --reload
```

The application will be available at:

- **API Base URL:** http://127.0.0.1:8000
- **Swagger API Documentation:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

## Running Tests

Execute automated tests using:

```powershell
pytest -v
```

## Running Evaluation

Run the evaluation dataset and safety checks:

```powershell
python -m tests.run_eval
```

The evaluation covers:

- Ticket classification accuracy.
- Priority classification.
- Safety and prompt-injection handling.
- Data-leakage protection.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| FastAPI | REST API and webhook |
| LangGraph | Agent workflow orchestration |
| Pydantic | Input validation and structured output |
| SQLite | Ticket, order, and FAQ storage |
| Groq API | LLM-powered classification and response generation |
| Pytest | Automated testing |
| GitHub Actions | Continuous Integration (CI) |

## Key Features

- AI-powered customer support ticket classification.
- Automatic category and priority detection.
- Order and FAQ information retrieval.
- LangGraph-based agent workflow.
- Policy-safe draft reply generation.
- Basic prompt-injection and data-leakage safeguards.
- SQLite-based ticket storage.
- Structured JSON API responses.
- Automated testing and evaluation.
- GitHub Actions CI integration.

## API Endpoint

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API health |
| POST | `/ticket` | Submits and processes a support ticket |

## Future Enhancements

- Integrate additional customer support channels.
- Add a dashboard to monitor ticket status.
- Implement human-in-the-loop ticket approval.
- Support additional ticket categories.
- Add ticket analytics and reporting.

---

**Developed as an AI-powered backend project using FastAPI and LangGraph.**
