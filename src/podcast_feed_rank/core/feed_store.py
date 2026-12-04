"""基于 SQLite WAL 模式的策略版本、配额账本、收听日志与审计单存储层。"""

from __future__ import annotations

import copy
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class OptimisticLockError(RuntimeError):
    """乐观锁版本号不匹配，拒绝陈旧提交覆盖最新状态。"""


@dataclass(frozen=True)
class PolicyRecord:
    policy_id: str
    policy_version: str
    lock_version: int
    config: dict[str, Any]
    updated_at: int


@dataclass(frozen=True)
class CreatorLedgerRow:
    creator_id: str
    creator_name: str
    tier: str
    weight: float
    allocated_impressions: int
    remaining_impressions: int
    version: int
    updated_at: int


def deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class FeedStore:
    """SQLite WAL 持久化存储，承载跨模块策略传播与配额乐观锁账本。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS rerank_policies (
                    policy_id TEXT PRIMARY KEY,
                    policy_version TEXT NOT NULL,
                    lock_version INTEGER NOT NULL,
                    config_json TEXT NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS creator_floor_ledgers (
                    creator_id TEXT PRIMARY KEY,
                    creator_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    weight REAL NOT NULL,
                    allocated_impressions INTEGER NOT NULL,
                    remaining_impressions INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    publish_ts INTEGER NOT NULL,
                    topic TEXT NOT NULL,
                    creator_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS listener_completion_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    listener_id TEXT NOT NULL,
                    episode_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    creator_id TEXT NOT NULL,
                    event_ts INTEGER NOT NULL,
                    listened_sec INTEGER NOT NULL,
                    duration_sec INTEGER NOT NULL,
                    completed INTEGER NOT NULL,
                    scene TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_completion_listener_ts
                    ON listener_completion_logs (listener_id, event_ts);

                CREATE TABLE IF NOT EXISTS exposure_history (
                    exposure_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    listener_id TEXT NOT NULL,
                    episode_id TEXT NOT NULL,
                    creator_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    rank_position INTEGER NOT NULL,
                    is_floor_slot INTEGER NOT NULL,
                    policy_version TEXT NOT NULL,
                    request_ts INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feed_telemetry_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    listener_id TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    policy_lock_version INTEGER NOT NULL,
                    quota_conserved INTEGER NOT NULL,
                    receipt_json TEXT NOT NULL,
                    created_ts INTEGER NOT NULL
                );
                """
            )

    def get_journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def bootstrap_from_files(
        self,
        policy_path: str | Path,
        catalog_path: str | Path,
        force_reset: bool = False,
    ) -> dict[str, int]:
        policy_raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        catalog_raw = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        now_ts = int(time.time())

        if force_reset:
            with self._connect() as conn:
                conn.execute("DELETE FROM exposure_history;")
                conn.execute("DELETE FROM feed_telemetry_receipts;")
                conn.execute("DELETE FROM listener_completion_logs;")
                conn.execute("DELETE FROM episodes;")
                conn.execute("DELETE FROM creator_floor_ledgers;")
                conn.execute("DELETE FROM rerank_policies;")

        policy_id = str(policy_raw.get("policy_id", "podcast_feed_default"))
        policy_version = str(policy_raw.get("policy_version", "v1.0.0"))
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM rerank_policies WHERE policy_id = ?;",
                (policy_id,),
            ).fetchone()
            if not exists:
                conn.execute(
                    """
                    INSERT INTO rerank_policies (
                        policy_id, policy_version, lock_version, config_json, updated_at
                    ) VALUES (?, ?, 1, ?, ?);
                    """,
                    (policy_id, policy_version, json.dumps(policy_raw, ensure_ascii=False), now_ts),
                )

            ledger_count = 0
            for row in catalog_raw.get("creator_floor_ledgers", []):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO creator_floor_ledgers (
                        creator_id, creator_name, tier, weight,
                        allocated_impressions, remaining_impressions, version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        str(row["creator_id"]),
                        str(row["creator_name"]),
                        str(row.get("tier", "emerging")),
                        float(row["weight"]),
                        int(row["allocated_impressions"]),
                        int(row["remaining_impressions"]),
                        int(row.get("version", 1)),
                        now_ts,
                    ),
                )
                ledger_count += 1

            ep_count = 0
            for ep in catalog_raw.get("episodes", []):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO episodes (
                        episode_id, payload_json, publish_ts, topic, creator_id
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        str(ep["episode_id"]),
                        json.dumps(ep, ensure_ascii=False),
                        int(ep["publish_ts"]),
                        str(ep["topic"]),
                        str(ep["creator_id"]),
                    ),
                )
                ep_count += 1

            existing_logs = conn.execute("SELECT COUNT(*) FROM listener_completion_logs;").fetchone()[0]
            log_count = 0
            if existing_logs == 0:
                for log in catalog_raw.get("listener_completion_logs", []):
                    conn.execute(
                        """
                        INSERT INTO listener_completion_logs (
                            listener_id, episode_id, topic, creator_id,
                            event_ts, listened_sec, duration_sec, completed, scene
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            str(log["listener_id"]),
                            str(log["episode_id"]),
                            str(log["topic"]),
                            str(log["creator_id"]),
                            int(log["event_ts"]),
                            int(log["listened_sec"]),
                            int(log["duration_sec"]),
                            1 if log.get("completed") else 0,
                            str(log.get("scene", "commute")),
                        ),
                    )
                    log_count += 1

        return {
            "episodes": ep_count,
            "creator_ledgers": ledger_count,
            "completion_logs_inserted": log_count,
        }

    def get_active_policy(self, policy_id: str = "podcast_feed_default") -> PolicyRecord:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT policy_id, policy_version, lock_version, config_json, updated_at
                FROM rerank_policies WHERE policy_id = ?;
                """,
                (policy_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Policy not found: {policy_id}")
        return PolicyRecord(
            policy_id=str(row["policy_id"]),
            policy_version=str(row["policy_version"]),
            lock_version=int(row["lock_version"]),
            config=json.loads(str(row["config_json"])),
            updated_at=int(row["updated_at"]),
        )

    def update_policy(
        self,
        policy_id: str,
        new_policy_version: str,
        overrides: dict[str, Any],
        expected_lock_version: int,
    ) -> PolicyRecord:
        current = self.get_active_policy(policy_id)
        merged = deep_merge_dict(current.config, overrides)
        merged["policy_version"] = new_policy_version
        now_ts = int(time.time())
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE rerank_policies
                SET policy_version = ?,
                    lock_version = lock_version + 1,
                    config_json = ?,
                    updated_at = ?
                WHERE policy_id = ? AND lock_version = ?;
                """,
                (
                    new_policy_version,
                    json.dumps(merged, ensure_ascii=False),
                    now_ts,
                    policy_id,
                    int(expected_lock_version),
                ),
            )
            if cursor.rowcount == 0:
                latest = conn.execute(
                    "SELECT lock_version, policy_version FROM rerank_policies WHERE policy_id = ?;",
                    (policy_id,),
                ).fetchone()
                actual_ver = int(latest["lock_version"]) if latest else -1
                raise OptimisticLockError(
                    f"Policy '{policy_id}' optimistic lock conflict: expected={expected_lock_version}, actual={actual_ver}"
                )
        return self.get_active_policy(policy_id)

    def upsert_episodes(self, episodes: list[dict[str, Any]]) -> int:
        with self._connect() as conn:
            for ep in episodes:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO episodes (
                        episode_id, payload_json, publish_ts, topic, creator_id
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        str(ep["episode_id"]),
                        json.dumps(ep, ensure_ascii=False),
                        int(ep["publish_ts"]),
                        str(ep["topic"]),
                        str(ep["creator_id"]),
                    ),
                )
        return len(episodes)

    def get_episodes_by_ids(self, episode_ids: list[str]) -> list[dict[str, Any]]:
        if not episode_ids:
            return []
        placeholders = ",".join("?" for _ in episode_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT episode_id, payload_json FROM episodes WHERE episode_id IN ({placeholders});",
                tuple(episode_ids),
            ).fetchall()
        by_id = {str(r["episode_id"]): json.loads(str(r["payload_json"])) for r in rows}
        return [by_id[eid] for eid in episode_ids if eid in by_id]

    def list_all_episodes(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM episodes ORDER BY episode_id ASC;"
            ).fetchall()
        return [json.loads(str(r["payload_json"])) for r in rows]

    def insert_completion_logs(self, logs: list[dict[str, Any]]) -> int:
        with self._connect() as conn:
            for log in logs:
                conn.execute(
                    """
                    INSERT INTO listener_completion_logs (
                        listener_id, episode_id, topic, creator_id,
                        event_ts, listened_sec, duration_sec, completed, scene
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        str(log["listener_id"]),
                        str(log["episode_id"]),
                        str(log["topic"]),
                        str(log["creator_id"]),
                        int(log["event_ts"]),
                        int(log["listened_sec"]),
                        int(log["duration_sec"]),
                        1 if log.get("completed") else 0,
                        str(log.get("scene", "commute")),
                    ),
                )
        return len(logs)

    def query_completion_logs_pit(
        self,
        listener_id: str,
        request_ts: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """严格 Point-in-Time 查询：仅返回 event_ts <= request_ts 的历史记录，并返回被拦截的未来记录数。"""
        with self._connect() as conn:
            valid_rows = conn.execute(
                """
                SELECT listener_id, episode_id, topic, creator_id,
                       event_ts, listened_sec, duration_sec, completed, scene
                FROM listener_completion_logs
                WHERE listener_id = ? AND event_ts <= ?
                ORDER BY event_ts ASC, log_id ASC;
                """,
                (listener_id, int(request_ts)),
            ).fetchall()
            future_count_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM listener_completion_logs
                WHERE listener_id = ? AND event_ts > ?;
                """,
                (listener_id, int(request_ts)),
            ).fetchone()
        records = [
            {
                "listener_id": str(r["listener_id"]),
                "episode_id": str(r["episode_id"]),
                "topic": str(r["topic"]),
                "creator_id": str(r["creator_id"]),
                "event_ts": int(r["event_ts"]),
                "listened_sec": int(r["listened_sec"]),
                "duration_sec": int(r["duration_sec"]),
                "completed": bool(r["completed"]),
                "scene": str(r["scene"]),
            }
            for r in valid_rows
        ]
        future_count = int(future_count_row["cnt"]) if future_count_row else 0
        return records, future_count

    def query_completion_logs_all(self, listener_id: str) -> list[dict[str, Any]]:
        """返回全量收听日志（仅供离线审计对照，不得用于线上特征拼装）。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT listener_id, episode_id, topic, creator_id,
                       event_ts, listened_sec, duration_sec, completed, scene
                FROM listener_completion_logs
                WHERE listener_id = ?
                ORDER BY event_ts ASC, log_id ASC;
                """,
                (listener_id,),
            ).fetchall()
        return [
            {
                "listener_id": str(r["listener_id"]),
                "episode_id": str(r["episode_id"]),
                "topic": str(r["topic"]),
                "creator_id": str(r["creator_id"]),
                "event_ts": int(r["event_ts"]),
                "listened_sec": int(r["listened_sec"]),
                "duration_sec": int(r["duration_sec"]),
                "completed": bool(r["completed"]),
                "scene": str(r["scene"]),
            }
            for r in rows
        ]

    def upsert_creator_ledger(
        self,
        creator_id: str,
        creator_name: str,
        tier: str,
        weight: float,
        allocated_impressions: int,
        remaining_impressions: int,
        version: int = 1,
    ) -> CreatorLedgerRow:
        now_ts = int(time.time())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO creator_floor_ledgers (
                    creator_id, creator_name, tier, weight,
                    allocated_impressions, remaining_impressions, version, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    creator_id,
                    creator_name,
                    tier,
                    float(weight),
                    int(allocated_impressions),
                    int(remaining_impressions),
                    int(version),
                    now_ts,
                ),
            )
        return self.get_creator_ledger(creator_id)

    def get_creator_ledger(self, creator_id: str) -> CreatorLedgerRow:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT creator_id, creator_name, tier, weight,
                       allocated_impressions, remaining_impressions, version, updated_at
                FROM creator_floor_ledgers WHERE creator_id = ?;
                """,
                (creator_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Creator floor ledger not found: {creator_id}")
        return CreatorLedgerRow(
            creator_id=str(row["creator_id"]),
            creator_name=str(row["creator_name"]),
            tier=str(row["tier"]),
            weight=float(row["weight"]),
            allocated_impressions=int(row["allocated_impressions"]),
            remaining_impressions=int(row["remaining_impressions"]),
            version=int(row["version"]),
            updated_at=int(row["updated_at"]),
        )

    def list_creator_ledgers(self) -> list[CreatorLedgerRow]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT creator_id, creator_name, tier, weight,
                       allocated_impressions, remaining_impressions, version, updated_at
                FROM creator_floor_ledgers
                ORDER BY creator_id ASC;
                """
            ).fetchall()
        return [
            CreatorLedgerRow(
                creator_id=str(r["creator_id"]),
                creator_name=str(r["creator_name"]),
                tier=str(r["tier"]),
                weight=float(r["weight"]),
                allocated_impressions=int(r["allocated_impressions"]),
                remaining_impressions=int(r["remaining_impressions"]),
                version=int(r["version"]),
                updated_at=int(r["updated_at"]),
            )
            for r in rows
        ]

    def consume_creator_quota(
        self,
        creator_id: str,
        amount: int,
        expected_version: int,
    ) -> CreatorLedgerRow:
        if amount <= 0:
            raise ValueError(f"Quota decrement amount must be positive, got {amount}")
        now_ts = int(time.time())
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE creator_floor_ledgers
                SET remaining_impressions = remaining_impressions - ?,
                    version = version + 1,
                    updated_at = ?
                WHERE creator_id = ? AND version = ? AND remaining_impressions >= ?;
                """,
                (int(amount), now_ts, creator_id, int(expected_version), int(amount)),
            )
            if cursor.rowcount == 0:
                row = conn.execute(
                    "SELECT version, remaining_impressions FROM creator_floor_ledgers WHERE creator_id = ?;",
                    (creator_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Creator floor ledger not found: {creator_id}")
                if int(row["version"]) != int(expected_version):
                    raise OptimisticLockError(
                        f"Creator '{creator_id}' ledger optimistic lock conflict: "
                        f"expected={expected_version}, actual={int(row['version'])}"
                    )
                raise ValueError(
                    f"Creator '{creator_id}' insufficient remaining quota: "
                    f"remaining={int(row['remaining_impressions'])}, requested={amount}"
                )
        return self.get_creator_ledger(creator_id)

    def consume_creator_quotas_atomic(
        self,
        decrements: list[tuple[str, int, int]],
    ) -> list[CreatorLedgerRow]:
        """事务性批量扣减配额，任一主播版本号冲突或余量不足即整批回滚。"""
        if not decrements:
            return []
        now_ts = int(time.time())
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            for creator_id, amount, expected_version in decrements:
                if amount <= 0:
                    continue
                cursor = conn.execute(
                    """
                    UPDATE creator_floor_ledgers
                    SET remaining_impressions = remaining_impressions - ?,
                        version = version + 1,
                        updated_at = ?
                    WHERE creator_id = ? AND version = ? AND remaining_impressions >= ?;
                    """,
                    (int(amount), now_ts, creator_id, int(expected_version), int(amount)),
                )
                if cursor.rowcount == 0:
                    row = conn.execute(
                        "SELECT version, remaining_impressions FROM creator_floor_ledgers WHERE creator_id = ?;",
                        (creator_id,),
                    ).fetchone()
                    conn.rollback()
                    if row is None:
                        raise KeyError(f"Creator floor ledger not found: {creator_id}")
                    if int(row["version"]) != int(expected_version):
                        raise OptimisticLockError(
                            f"Creator '{creator_id}' ledger optimistic lock conflict: "
                            f"expected={expected_version}, actual={int(row['version'])}"
                        )
                    raise ValueError(
                        f"Creator '{creator_id}' insufficient quota: "
                        f"remaining={int(row['remaining_impressions'])}, requested={amount}"
                    )
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()
        return [self.get_creator_ledger(cid) for cid, amt, _ in decrements if amt > 0]

    def refill_creator_quota(
        self,
        creator_id: str,
        delta_impressions: int,
        expected_version: int,
    ) -> CreatorLedgerRow:
        if delta_impressions <= 0:
            raise ValueError(f"Refill delta must be positive, got {delta_impressions}")
        now_ts = int(time.time())
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE creator_floor_ledgers
                SET allocated_impressions = allocated_impressions + ?,
                    remaining_impressions = remaining_impressions + ?,
                    version = version + 1,
                    updated_at = ?
                WHERE creator_id = ? AND version = ?;
                """,
                (
                    int(delta_impressions),
                    int(delta_impressions),
                    now_ts,
                    creator_id,
                    int(expected_version),
                ),
            )
            if cursor.rowcount == 0:
                row = conn.execute(
                    "SELECT version FROM creator_floor_ledgers WHERE creator_id = ?;",
                    (creator_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Creator floor ledger not found: {creator_id}")
                raise OptimisticLockError(
                    f"Creator '{creator_id}' refill optimistic lock conflict: "
                    f"expected={expected_version}, actual={int(row['version'])}"
                )
        return self.get_creator_ledger(creator_id)

    def record_exposures(self, records: list[dict[str, Any]]) -> int:
        if not records:
            return 0
        with self._connect() as conn:
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO exposure_history (
                        request_id, listener_id, episode_id, creator_id, topic,
                        rank_position, is_floor_slot, policy_version, request_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        str(rec["request_id"]),
                        str(rec["listener_id"]),
                        str(rec["episode_id"]),
                        str(rec["creator_id"]),
                        str(rec["topic"]),
                        int(rec["rank_position"]),
                        1 if rec.get("is_floor_slot") else 0,
                        str(rec["policy_version"]),
                        int(rec["request_ts"]),
                    ),
                )
        return len(records)

    def list_recent_exposures(
        self,
        listener_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if listener_id:
                rows = conn.execute(
                    """
                    SELECT request_id, listener_id, episode_id, creator_id, topic,
                           rank_position, is_floor_slot, policy_version, request_ts
                    FROM exposure_history
                    WHERE listener_id = ?
                    ORDER BY exposure_id DESC
                    LIMIT ?;
                    """,
                    (listener_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT request_id, listener_id, episode_id, creator_id, topic,
                           rank_position, is_floor_slot, policy_version, request_ts
                    FROM exposure_history
                    ORDER BY exposure_id DESC
                    LIMIT ?;
                    """,
                    (int(limit),),
                ).fetchall()
        return [
            {
                "request_id": str(r["request_id"]),
                "listener_id": str(r["listener_id"]),
                "episode_id": str(r["episode_id"]),
                "creator_id": str(r["creator_id"]),
                "topic": str(r["topic"]),
                "rank_position": int(r["rank_position"]),
                "is_floor_slot": bool(r["is_floor_slot"]),
                "policy_version": str(r["policy_version"]),
                "request_ts": int(r["request_ts"]),
            }
            for r in rows
        ]

    def save_telemetry_receipt(self, receipt: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO feed_telemetry_receipts (
                    receipt_id, request_id, listener_id, policy_version,
                    policy_lock_version, quota_conserved, receipt_json, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(receipt["receipt_id"]),
                    str(receipt["request_id"]),
                    str(receipt["listener_id"]),
                    str(receipt["policy_version"]),
                    int(receipt["policy_lock_version"]),
                    1 if receipt.get("quota_conserved") else 0,
                    json.dumps(receipt, ensure_ascii=False),
                    int(receipt.get("created_ts", int(time.time()))),
                ),
            )

    def list_telemetry_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT receipt_json FROM feed_telemetry_receipts
                ORDER BY created_ts DESC, receipt_id DESC
                LIMIT ?;
                """,
                (int(limit),),
            ).fetchall()
        return [json.loads(str(r["receipt_json"])) for r in rows]
