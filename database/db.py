"""SQLite database initialization, migrations, helpers, and sample seed data."""

import json
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from werkzeug.security import generate_password_hash

from config import Config


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with Row factory enabled."""
    os.makedirs(os.path.dirname(Config.DATABASE_PATH), exist_ok=True)
    conn = sqlite3.connect(Config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(predict_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None) -> None:
    """Create database tables, apply lightweight migrations, and seed initial demo data."""
    conn = get_connection()
    try:
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Fraud Analyst',
                is_admin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )

        # Safe migration: older databases have no is_admin column. The seeded demo
        # account is the administrator; self-registered users are regular analysts.
        user_cols = {row["name"] for row in cursor.execute("PRAGMA table_info(users)").fetchall()}
        if "is_admin" not in user_cols:
            cursor.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")
            cursor.execute(
                "UPDATE users SET is_admin = 1 WHERE email = ?", (Config.DEFAULT_ADMIN_EMAIL,)
            )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT UNIQUE NOT NULL,
                user_id INTEGER,
                amount REAL NOT NULL,
                transaction_time REAL NOT NULL,
                features_json TEXT NOT NULL,
                explanation_json TEXT,
                prediction TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                confidence REAL NOT NULL,
                risk_level TEXT NOT NULL,
                alert_status TEXT NOT NULL DEFAULT 'None',
                reviewed_by TEXT,
                reviewed_at TEXT,
                review_note TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
            """
        )

        # Safe migration for existing databases created before explanation_json was added
        existing_cols = {
            row["name"]
            for row in cursor.execute("PRAGMA table_info(transactions)").fetchall()
        }
        if "explanation_json" not in existing_cols:
            cursor.execute("ALTER TABLE transactions ADD COLUMN explanation_json TEXT")

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS notification_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                enabled INTEGER NOT NULL DEFAULT 1,
                admin_email TEXT NOT NULL,
                smtp_host TEXT NOT NULL,
                smtp_port INTEGER NOT NULL DEFAULT 587,
                smtp_user TEXT NOT NULL DEFAULT '',
                smtp_password TEXT NOT NULL DEFAULT '',
                use_tls INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS email_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recipient TEXT NOT NULL,
                subject TEXT NOT NULL,
                transaction_id TEXT,
                fraud_probability REAL,
                status TEXT NOT NULL,
                detail TEXT,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.commit()

        # Seed default user if empty
        user_count = cursor.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if user_count == 0:
            cursor.execute(
                """
                INSERT INTO users (full_name, email, password_hash, role, is_admin, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (
                    "Alex Morgan",
                    Config.DEFAULT_ADMIN_EMAIL,
                    generate_password_hash("Admin@123"),
                    "Administrator",
                    now_str,
                ),
            )
            conn.commit()

        # Seed default notification settings row (id=1) if empty
        settings_count = cursor.execute("SELECT COUNT(*) FROM notification_settings").fetchone()[0]
        if settings_count == 0:
            cursor.execute(
                """
                INSERT INTO notification_settings (
                    id, enabled, admin_email, smtp_host, smtp_port,
                    smtp_user, smtp_password, use_tls, updated_at
                )
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    1,
                    Config.ADMIN_ALERT_EMAIL,
                    Config.SMTP_HOST,
                    Config.SMTP_PORT,
                    Config.SMTP_USER,
                    Config.SMTP_PASSWORD,
                    1 if Config.SMTP_USE_TLS else 0,
                    now_str,
                ),
            )
            conn.commit()

        # Seed sample transactions if empty and ML prediction function is available
        txn_count = cursor.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        if txn_count == 0 and predict_fn is not None:
            _seed_sample_transactions(conn, predict_fn)
    finally:
        conn.close()


def _seed_sample_transactions(
    conn: sqlite3.Connection,
    predict_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    """Populate realistic initial transactions scored by the actual ML model."""
    if not os.path.exists(Config.SAMPLE_CASES_PATH):
        return

    with open(Config.SAMPLE_CASES_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    genuine_base = cases.get("genuine", {}).get("features", {})
    medium_base = cases.get("medium", {}).get("features", {})
    fraud_base = cases.get("fraud", {}).get("features", {})

    if not genuine_base or not fraud_base:
        return

    sample_specs = [
        ("TXN-2026-1001", genuine_base, 42.50, 11200.0, 6, "None"),
        ("TXN-2026-1002", genuine_base, 118.90, 15420.0, 5, "None"),
        ("TXN-2026-1003", fraud_base, 1295.00, 21840.0, 5, "Reviewed"),
        ("TXN-2026-1004", genuine_base, 27.40, 29310.0, 4, "None"),
        ("TXN-2026-1005", medium_base or genuine_base, 485.75, 36100.0, 4, None),
        ("TXN-2026-1006", genuine_base, 89.20, 44210.0, 3, "None"),
        ("TXN-2026-1007", fraud_base, 2410.00, 51890.0, 3, "Pending Review"),
        ("TXN-2026-1008", genuine_base, 64.00, 60340.0, 2, "None"),
        ("TXN-2026-1009", genuine_base, 153.60, 71200.0, 1, "None"),
        ("TXN-2026-1010", fraud_base, 879.40, 82450.0, 1, "Pending Review"),
        ("TXN-2026-1011", genuine_base, 31.80, 91020.0, 0, "None"),
        ("TXN-2026-1012", genuine_base, 210.15, 95400.0, 0, "None"),
    ]

    cursor = conn.cursor()
    admin_row = cursor.execute("SELECT id FROM users ORDER BY id ASC LIMIT 1").fetchone()
    admin_id = admin_row["id"] if admin_row else 1

    now = datetime.now()
    for idx, (txn_id, base_features, amount, txn_time, days_ago, forced_alert) in enumerate(sample_specs):
        features = dict(base_features)
        features["Amount"] = amount
        features["Time"] = txn_time

        result = predict_fn(features)
        created_dt = now - timedelta(days=days_ago, hours=(11 - idx) % 10, minutes=(idx * 17) % 60)
        created_str = created_dt.strftime("%Y-%m-%d %H:%M:%S")

        if forced_alert is not None and result["is_suspicious"]:
            alert_status = forced_alert
        else:
            alert_status = "Pending Review" if result["is_suspicious"] else "None"

        reviewed_by = "Alex Morgan" if alert_status == "Reviewed" else None
        reviewed_at = (created_dt + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S") if alert_status == "Reviewed" else None
        review_note = "Verified with cardholder; card blocked and reissued." if alert_status == "Reviewed" else None

        cursor.execute(
            """
            INSERT INTO transactions (
                transaction_id, user_id, amount, transaction_time, features_json,
                explanation_json, prediction, fraud_probability, confidence, risk_level,
                alert_status, reviewed_by, reviewed_at, review_note, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                txn_id,
                admin_id,
                float(amount),
                float(txn_time),
                json.dumps(features),
                json.dumps(result.get("explanation", {})),
                result["prediction"],
                result["fraud_probability"],
                result["confidence"],
                result["risk_level"],
                alert_status,
                reviewed_by,
                reviewed_at,
                review_note,
                created_str,
            ),
        )
    conn.commit()
