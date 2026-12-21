"""Neon (Lakebase Postgres) connection pool and prediction history helpers.

Reads ``DATABASE_URL`` from the environment (or a local ``.env`` file via
python-dotenv). When ``DATABASE_URL`` is unset, all operations degrade
gracefully to no-ops so inference and local runs without a database still work.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()

logger = logging.getLogger(__name__)

_pool: ConnectionPool | None = None


def _database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def init_pool() -> None:
    """Initialize the Postgres connection pool if DATABASE_URL is configured."""
    global _pool
    if _pool is not None:
        return
    url = _database_url()
    if not url:
        return
    _pool = ConnectionPool(
        conninfo=url,
        min_size=1,
        max_size=5,
        open=True,
        check=ConnectionPool.check_connection,
    )


def close_pool() -> None:
    """Close the Postgres connection pool on shutdown."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def _get_pool() -> ConnectionPool | None:
    if _pool is None and _database_url():
        init_pool()
    return _pool


def db_status() -> dict[str, Any]:
    """Return database connectivity status for /api/health."""
    if not _database_url():
        return {"configured": False, "connected": False}
    pool = _get_pool()
    if pool is None:
        return {"configured": False, "connected": False}
    try:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return {"configured": True, "connected": True}
    except Exception as e:
        return {
            "configured": True,
            "connected": False,
            "error": f"{type(e).__name__}: {e}",
        }


def log_prediction(result: dict[str, Any]) -> int | None:
    """Persist a prediction summary row and return its ID, or None if skipped."""
    pool = _get_pool()
    if pool is None:
        return None
    image_info = result.get("image") or {}
    model_info = result.get("model") or {}
    try:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO predictions (
                        filename, probability, verdict, confidence_band,
                        threshold, calibrated, logit, image_width,
                        image_height, backbone, weights_kind, explanation
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        str(result.get("filename") or "upload"),
                        float(result["probability"]),
                        str(result["verdict"]),
                        str(result["confidence_band"]),
                        float(result["threshold"]),
                        bool(result["calibrated"]),
                        float(result["logit"]),
                        int(image_info.get("width", 0)),
                        int(image_info.get("height", 0)),
                        str(model_info.get("backbone", "")),
                        str(model_info.get("weights_kind", "")),
                        str(result.get("explanation") or ""),
                    ),
                )
                row = cur.fetchone()
            conn.commit()
        return int(row[0]) if row else None
    except Exception as e:
        logger.warning("Failed to log prediction to Postgres: %s", e)
        return None


def list_predictions(limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
    """Return recent predictions ordered newest-first."""
    pool = _get_pool()
    if pool is None:
        return []
    safe_limit = max(1, min(limit, 100))
    safe_offset = max(0, offset)
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    id,
                    created_at,
                    filename,
                    probability,
                    verdict,
                    confidence_band,
                    threshold,
                    calibrated,
                    logit,
                    image_width,
                    image_height,
                    backbone,
                    weights_kind,
                    explanation
                FROM predictions
                ORDER BY created_at DESC, id DESC
                LIMIT %s OFFSET %s
                """,
                (safe_limit, safe_offset),
            )
            rows = cur.fetchall()
    for row in rows:
        if row.get("created_at") is not None:
            row["created_at"] = row["created_at"].isoformat()
    return rows
