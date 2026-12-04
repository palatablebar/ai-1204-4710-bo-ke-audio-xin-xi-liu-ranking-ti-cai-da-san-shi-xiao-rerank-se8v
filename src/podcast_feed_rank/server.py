"""基于标准库 ThreadingHTTPServer 的播客音频信息流精排与重排诊断 API 服务。"""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from podcast_feed_rank.core.feed_store import FeedStore, OptimisticLockError
from podcast_feed_rank.creator_floor.service import CreatorFloorService
from podcast_feed_rank.feed_telemetry.service import FeedTelemetryService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest

AVAILABLE_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "服务存活与 SQLite WAL 状态检查"},
    {"method": "GET", "path": "/routes", "summary": "列出全部可用诊断与重排接口"},
    {"method": "GET", "path": "/api/policy", "summary": "读取当前生效重排策略与乐观锁版本"},
    {"method": "POST", "path": "/api/policy/update", "summary": "基于乐观锁版本更新重排策略"},
    {"method": "GET", "path": "/api/quotas", "summary": "查询新锐主播保量配额账本"},
    {"method": "POST", "path": "/api/quotas/refill", "summary": "基于乐观锁版本补充新锐主播曝光配额"},
    {"method": "POST", "path": "/api/feed/rank", "summary": "执行单条听众请求精排与重排"},
    {"method": "POST", "path": "/api/feed/rank-batch", "summary": "执行批量听众请求批不变精排重排"},
    {"method": "GET", "path": "/api/telemetry/receipts", "summary": "查询多阶段折损与配额守恒审计单"},
)


def dispatch_request(
    method: str,
    raw_path: str,
    body: dict[str, Any] | None,
    store: FeedStore,
) -> tuple[int, dict[str, Any]]:
    """无套接字依赖的请求分发器，供 HTTP Handler 与自动化测试共同调用。"""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    verb = method.upper()
    payload = body if isinstance(body, dict) else {}

    telemetry = FeedTelemetryService(store)
    floor_svc = CreatorFloorService(store)

    try:
        if verb == "GET" and path == "/healthz":
            active = telemetry.get_active_policy()
            return int(HTTPStatus.OK), {
                "status": "ok",
                "journal_mode": store.get_journal_mode(),
                "policy_version": active.policy_version,
                "policy_lock_version": active.lock_version,
            }

        if verb == "GET" and path == "/routes":
            return int(HTTPStatus.OK), {"routes": list(AVAILABLE_ROUTES)}

        if verb == "GET" and path == "/api/policy":
            active = telemetry.get_active_policy()
            return int(HTTPStatus.OK), {
                "policy_id": active.policy_id,
                "policy_version": active.policy_version,
                "lock_version": active.lock_version,
                "updated_at": active.updated_at,
                "config": active.config,
            }

        if verb == "POST" and path == "/api/policy/update":
            new_version = str(payload.get("new_policy_version", "")).strip()
            if not new_version:
                return int(HTTPStatus.BAD_REQUEST), {"error": "new_policy_version is required"}
            if "expected_lock_version" not in payload:
                return int(HTTPStatus.BAD_REQUEST), {"error": "expected_lock_version is required"}
            updated = telemetry.update_rerank_policy(
                new_policy_version=new_version,
                overrides=dict(payload.get("overrides", {})),
                expected_lock_version=int(payload["expected_lock_version"]),
            )
            return int(HTTPStatus.OK), {
                "policy_id": updated.policy_id,
                "policy_version": updated.policy_version,
                "lock_version": updated.lock_version,
                "updated_at": updated.updated_at,
            }

        if verb == "GET" and path == "/api/quotas":
            rows = floor_svc.get_quota_snapshot()
            return int(HTTPStatus.OK), {
                "quotas": [
                    {
                        "creator_id": r.creator_id,
                        "creator_name": r.creator_name,
                        "tier": r.tier,
                        "weight": r.weight,
                        "allocated_impressions": r.allocated_impressions,
                        "remaining_impressions": r.remaining_impressions,
                        "version": r.version,
                    }
                    for r in rows
                ]
            }

        if verb == "POST" and path == "/api/quotas/refill":
            creator_id = str(payload.get("creator_id", "")).strip()
            if not creator_id:
                return int(HTTPStatus.BAD_REQUEST), {"error": "creator_id is required"}
            row = floor_svc.refill_quota(
                creator_id=creator_id,
                delta_impressions=int(payload["delta_impressions"]),
                expected_version=int(payload["expected_version"]),
            )
            return int(HTTPStatus.OK), {
                "creator_id": row.creator_id,
                "allocated_impressions": row.allocated_impressions,
                "remaining_impressions": row.remaining_impressions,
                "version": row.version,
            }

        if verb == "POST" and path == "/api/feed/rank":
            if "listener_id" not in payload or "request_ts" not in payload:
                return int(HTTPStatus.BAD_REQUEST), {
                    "error": "listener_id and request_ts are required"
                }
            req = ListenerContextRequest.from_dict(payload)
            commit_state = bool(payload.get("commit_state", True))
            resp = telemetry.execute_feed_request(req, commit_state=commit_state)
            return int(HTTPStatus.OK), resp.to_dict()

        if verb == "POST" and path == "/api/feed/rank-batch":
            raw_list = payload.get("requests")
            if not isinstance(raw_list, list) or not raw_list:
                return int(HTTPStatus.BAD_REQUEST), {"error": "requests list is required"}
            reqs = [ListenerContextRequest.from_dict(item) for item in raw_list]
            commit_state = bool(payload.get("commit_state", True))
            resps = telemetry.execute_batch_requests(reqs, commit_state=commit_state)
            return int(HTTPStatus.OK), {
                "count": len(resps),
                "results": [r.to_dict() for r in resps],
            }

        if verb == "GET" and path == "/api/telemetry/receipts":
            limit = int(query.get("limit", ["20"])[0])
            receipts = telemetry.list_recent_receipts(limit=max(1, min(100, limit)))
            return int(HTTPStatus.OK), {"count": len(receipts), "receipts": receipts}

        return int(HTTPStatus.NOT_FOUND), {"error": f"Route not found: {verb} {path}"}
    except OptimisticLockError as exc:
        return int(HTTPStatus.CONFLICT), {"error": str(exc), "code": "optimistic_lock_conflict"}
    except (KeyError, ValueError, TypeError) as exc:
        return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}


def create_http_server(host: str, port: int, store: FeedStore) -> ThreadingHTTPServer:
    class FeedRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return None
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            status_code, data = dispatch_request("GET", self.path, None, store)
            self._send_json(status_code, data)

        def do_POST(self) -> None:
            try:
                body = self._read_json_body()
            except json.JSONDecodeError as exc:
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": f"Invalid JSON: {exc}"})
                return
            status_code, data = dispatch_request("POST", self.path, body, store)
            self._send_json(status_code, data)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), FeedRequestHandler)


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="播客音频信息流精排 HTTP 诊断服务")
    parser.add_argument("--host", default=os.environ.get("PODCAST_SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PODCAST_SERVER_PORT", "8000")))
    parser.add_argument(
        "--db",
        default=os.environ.get("PODCAST_FEED_DB", str(root / "data" / "podcast_feed.sqlite3")),
    )
    parser.add_argument(
        "--policy",
        default=os.environ.get("PODCAST_POLICY_PATH", str(root / "configs" / "feed_policy.json")),
    )
    parser.add_argument(
        "--sample-dir",
        default=os.environ.get("PODCAST_SAMPLE_DIR", str(root / "sample_data")),
    )
    args = parser.parse_args(argv)

    store = FeedStore(args.db)
    policy_path = Path(args.policy)
    catalog_path = Path(args.sample_dir) / "podcast_catalog.json"
    if policy_path.is_file() and catalog_path.is_file():
        store.bootstrap_from_files(policy_path, catalog_path, force_reset=False)

    server = create_http_server(args.host, args.port, store)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
