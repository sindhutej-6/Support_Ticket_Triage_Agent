import os
import sqlite3
from datetime import datetime, timezone
from typing import Any

DEFAULT_DB_PATH = os.path.join("data", "support_triage.db")


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create parent directory if needed and return a SQLite connection."""
    parent_dir = os.path.dirname(db_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create orders, faq, and tickets tables and seed sample data if empty."""
    conn = get_connection(db_path)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer_email TEXT NOT NULL,
            item_name TEXT NOT NULL,
            status TEXT NOT NULL,
            amount REAL NOT NULL
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS faq (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_email TEXT NOT NULL,
            order_id TEXT,
            message TEXT NOT NULL,
            category TEXT NOT NULL,
            priority TEXT NOT NULL,
            draft_reply TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    # Seed sample orders only when orders table is empty
    cursor.execute("SELECT COUNT(*) AS cnt FROM orders")
    if cursor.fetchone()["cnt"] == 0:
        sample_orders = [
            ("ORD-101", "asha@example.com", "Pro Annual Plan", "paid", 99.00),
            ("ORD-102", "ravi@example.com", "Starter Monthly Plan", "refund_pending", 19.00),
            ("ORD-103", "meera@example.com", "Team Seat Add-on", "failed_payment", 49.00),
        ]
        cursor.executemany(
            """
            INSERT INTO orders (order_id, customer_email, item_name, status, amount)
            VALUES (?, ?, ?, ?, ?)
            """,
            sample_orders,
        )

    # Seed sample FAQ rows only when faq table is empty
    cursor.execute("SELECT COUNT(*) AS cnt FROM faq")
    if cursor.fetchone()["cnt"] == 0:
        sample_faqs = [
            (
                "billing",
                "How do I request a refund for a duplicate charge?",
                "Duplicate charges are eligible for a full refund within 14 days. Share your order ID and billing email so support can verify and process it.",
            ),
            (
                "billing",
                "Do you offer student or annual discounts?",
                "Yes, annual plans save 20% compared to monthly billing, and verified students can request a 30% discount.",
            ),
            (
                "bug",
                "Why does CSV export fail or return an error?",
                "Large exports over 50,000 rows can time out on slow connections. Try filtering by date range first or clearing browser cache.",
            ),
            (
                "general",
                "How do I update my account email address?",
                "Go to Account Settings > Profile > Email, enter your new address, and confirm via the verification link sent to your inbox.",
            ),
        ]
        cursor.executemany(
            """
            INSERT INTO faq (category, question, answer)
            VALUES (?, ?, ?)
            """,
            sample_faqs,
        )

    conn.commit()
    conn.close()


def lookup_order(order_id: str, db_path: str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch a single order by order_id using parameterized SQL."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT order_id, customer_email, item_name, status, amount FROM orders WHERE order_id = ?",
        (order_id.strip().upper(),),
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def search_faq(query: str, db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Search FAQ rows matching keywords in question, answer, or category."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    like_pattern = f"%{query.strip()}%"
    cursor.execute(
        """
        SELECT id, category, question, answer
        FROM faq
        WHERE question LIKE ? OR answer LIKE ? OR category LIKE ?
        """,
        (like_pattern, like_pattern, like_pattern),
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_ticket(
    customer_email: str,
    message: str,
    category: str,
    priority: str,
    draft_reply: str,
    order_id: str | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Insert a triaged ticket into the tickets table and return the new ticket ID."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    created_at = datetime.now(timezone.utc).isoformat()
    cursor.execute(
        """
        INSERT INTO tickets (customer_email, order_id, message, category, priority, draft_reply, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            customer_email.strip(),
            order_id.strip().upper() if order_id else None,
            message.strip(),
            category,
            priority,
            draft_reply.strip(),
            created_at,
        ),
    )
    ticket_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return int(ticket_id)


if __name__ == "__main__":
    init_db()
    print("Database initialized.")
    print("Order ORD-102:", lookup_order("ord-102"))
    print("FAQ 'refund':", search_faq("refund"))
    new_id = save_ticket(
        customer_email="ravi@example.com",
        order_id="ORD-102",
        message="Checking status of my refund for ORD-102.",
        category="billing",
        priority="medium",
        draft_reply="Hi Ravi, your order ORD-102 currently has status refund_pending.",
    )
    print("Saved test ticket with ID:", new_id)