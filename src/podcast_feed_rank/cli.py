"""播客音频信息流精排与重排命令行入口（纯标准库 argparse）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from podcast_feed_rank.core.feed_store import FeedStore, OptimisticLockError
from podcast_feed_rank.creator_floor.service import CreatorFloorService
from podcast_feed_rank.feed_telemetry.service import FeedTelemetryService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_paths() -> tuple[Path, Path, Path]:
    root = _project_root()
    db_path = Path(os.environ.get("PODCAST_FEED_DB", str(root / "data" / "podcast_feed.sqlite3")))
    policy_path = Path(os.environ.get("PODCAST_POLICY_PATH", str(root / "configs" / "feed_policy.json")))
    sample_dir = Path(os.environ.get("PODCAST_SAMPLE_DIR", str(root / "sample_data")))
    return db_path, policy_path, sample_dir


def _init_store(db_path: Path, policy_path: Path, sample_dir: Path, force_reset: bool = False) -> FeedStore:
    store = FeedStore(db_path)
    catalog_path = sample_dir / "podcast_catalog.json"
    if policy_path.is_file() and catalog_path.is_file():
        store.bootstrap_from_files(policy_path, catalog_path, force_reset=force_reset)
    return store


def run_demo_scenario(db_path: Path, policy_path: Path, sample_dir: Path) -> dict[str, Any]:
    store = _init_store(db_path, policy_path, sample_dir, force_reset=True)
    telemetry = FeedTelemetryService(store)
    floor_svc = CreatorFloorService(store)

    req_payload = json.loads((sample_dir / "feed_requests.json").read_text(encoding="utf-8"))
    requests = [ListenerContextRequest.from_dict(item) for item in req_payload.get("requests", [])]

    before_responses = telemetry.execute_batch_requests(requests, commit_state=True)

    update_pack = json.loads((sample_dir / "policy_update_pack.json").read_text(encoding="utf-8"))
    upd = update_pack["policy_update"]
    updated_policy = telemetry.update_rerank_policy(
        new_policy_version=str(upd["new_policy_version"]),
        overrides=dict(upd.get("overrides", {})),
        expected_lock_version=int(upd["expected_lock_version"]),
    )

    after_first = telemetry.execute_feed_request(requests[0], commit_state=True)
    ledgers = [
        {
            "creator_id": row.creator_id,
            "remaining_impressions": row.remaining_impressions,
            "allocated_impressions": row.allocated_impressions,
            "version": row.version,
        }
        for row in floor_svc.get_quota_snapshot()
    ]

    return {
        "mode": "demo",
        "journal_mode": store.get_journal_mode(),
        "initial_policy_version": before_responses[0].policy_version if before_responses else "",
        "updated_policy_version": updated_policy.policy_version,
        "updated_lock_version": updated_policy.lock_version,
        "batch_request_count": len(before_responses),
        "before_first_feed": [item["episode_id"] for item in before_responses[0].feed_items],
        "after_policy_update_feed": [item["episode_id"] for item in after_first.feed_items],
        "after_policy_audit": after_first.audit_receipt.to_dict(),
        "creator_ledgers": ledgers,
    }


def run_degraded_scenario(db_path: Path, policy_path: Path, sample_dir: Path) -> dict[str, Any]:
    store = _init_store(db_path, policy_path, sample_dir, force_reset=True)
    degraded_raw = json.loads((sample_dir / "degraded_feed_requests.json").read_text(encoding="utf-8"))

    store.insert_completion_logs(degraded_raw.get("future_leakage_logs", []))
    store.upsert_episodes(degraded_raw.get("dirty_episodes", []))

    telemetry = FeedTelemetryService(store)
    req = ListenerContextRequest.from_dict(degraded_raw["request"])
    response = telemetry.execute_feed_request(req, commit_state=True)

    # 验证陈旧版本号提交被乐观锁拒绝
    stale_lock_rejected = False
    try:
        telemetry.update_rerank_policy(
            new_policy_version="v99.stale",
            overrides={},
            expected_lock_version=999,
        )
    except OptimisticLockError:
        stale_lock_rejected = True

    return {
        "mode": "degraded",
        "scenario_name": degraded_raw.get("scenario_name", "degraded"),
        "stale_lock_rejected": stale_lock_rejected,
        "feed_count": len(response.feed_items),
        "feed_items": list(response.feed_items),
        "listener_profile": response.listener_profile,
        "audit_receipt": response.audit_receipt.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    default_db, default_policy, default_sample = _default_paths()
    parser = argparse.ArgumentParser(
        prog="podcast-feed-rank",
        description="播客音频信息流精排与题材打散时效重排引擎 CLI",
    )
    parser.add_argument("--db", default=str(default_db), help="SQLite 数据库文件路径")
    parser.add_argument("--policy", default=str(default_policy), help="默认策略 JSON 路径")
    parser.add_argument("--sample-dir", default=str(default_sample), help="样例数据目录")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="执行标准信息流重排与策略版本更新传播演示")
    sub.add_parser("degraded", help="执行脏数据/未来穿越/极端Logit/OOD降级演练")

    p_upd = sub.add_parser("update-policy", help="按乐观锁版本更新重排策略")
    p_upd.add_argument("--policy-file", help="包含 policy_update 字段的 JSON 文件")
    p_upd.add_argument("--new-version", help="新策略版本号")
    p_upd.add_argument("--expected-version", type=int, help="期望的乐观锁版本号")
    p_upd.add_argument("--overrides-json", default="{}", help="策略覆盖参数 JSON 字符串")

    p_rank = sub.add_parser("rank", help="对单条听众请求执行精排与重排")
    p_rank.add_argument("--request-file", help="请求 JSON 文件路径")
    p_rank.add_argument("--listener-id", default="u_commute_01", help="听众 ID")
    p_rank.add_argument("--request-id", default="req_cli_001", help="请求 ID")
    p_rank.add_argument("--request-ts", type=int, default=1763452800, help="请求时间戳（秒）")
    p_rank.add_argument("--scene", default="commute", help="收听场景")
    p_rank.add_argument("--feed-size", type=int, default=8, help="返回信息流条数")
    p_rank.add_argument("--dry-run", action="store_true", help="仅预演不扣减账本")

    p_quota = sub.add_parser("quota-status", help="查看新锐主播保量配额账本与最近审计单")
    p_quota.add_argument("--limit", type=int, default=5, help="返回最近审计单数量")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    db_path = Path(args.db)
    policy_path = Path(args.policy)
    sample_dir = Path(args.sample_dir)

    if args.command == "demo":
        output = run_demo_scenario(db_path, policy_path, sample_dir)
    elif args.command == "degraded":
        output = run_degraded_scenario(db_path, policy_path, sample_dir)
    elif args.command == "update-policy":
        store = _init_store(db_path, policy_path, sample_dir, force_reset=False)
        telemetry = FeedTelemetryService(store)
        if args.policy_file:
            raw = json.loads(Path(args.policy_file).read_text(encoding="utf-8"))
            upd = raw.get("policy_update", raw)
            new_ver = str(upd["new_policy_version"])
            expected_ver = int(upd["expected_lock_version"])
            overrides = dict(upd.get("overrides", {}))
        else:
            if not args.new_version or args.expected_version is None:
                parser.error("update-policy 需要 --policy-file 或同时提供 --new-version 与 --expected-version")
            new_ver = str(args.new_version)
            expected_ver = int(args.expected_version)
            overrides = json.loads(args.overrides_json)
        try:
            updated = telemetry.update_rerank_policy(
                new_policy_version=new_ver,
                overrides=overrides,
                expected_lock_version=expected_ver,
            )
            output = {
                "status": "updated",
                "policy_id": updated.policy_id,
                "policy_version": updated.policy_version,
                "lock_version": updated.lock_version,
            }
        except OptimisticLockError as exc:
            print(json.dumps({"status": "conflict", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 2
    elif args.command == "rank":
        store = _init_store(db_path, policy_path, sample_dir, force_reset=False)
        telemetry = FeedTelemetryService(store)
        if args.request_file:
            raw_req = json.loads(Path(args.request_file).read_text(encoding="utf-8"))
            if "requests" in raw_req and raw_req["requests"]:
                req = ListenerContextRequest.from_dict(raw_req["requests"][0])
            elif "request" in raw_req:
                req = ListenerContextRequest.from_dict(raw_req["request"])
            else:
                req = ListenerContextRequest.from_dict(raw_req)
        else:
            req = ListenerContextRequest(
                request_id=str(args.request_id),
                listener_id=str(args.listener_id),
                request_ts=int(args.request_ts),
                scene=str(args.scene),
                feed_size=int(args.feed_size),
            )
        response = telemetry.execute_feed_request(req, commit_state=not args.dry_run)
        output = response.to_dict()
    elif args.command == "quota-status":
        store = _init_store(db_path, policy_path, sample_dir, force_reset=False)
        floor_svc = CreatorFloorService(store)
        telemetry = FeedTelemetryService(store)
        active_pol = telemetry.get_active_policy()
        output = {
            "active_policy_version": active_pol.policy_version,
            "active_policy_lock_version": active_pol.lock_version,
            "creator_ledgers": [
                {
                    "creator_id": row.creator_id,
                    "creator_name": row.creator_name,
                    "weight": row.weight,
                    "allocated_impressions": row.allocated_impressions,
                    "remaining_impressions": row.remaining_impressions,
                    "version": row.version,
                }
                for row in floor_svc.get_quota_snapshot()
            ],
            "recent_receipts": telemetry.list_recent_receipts(limit=int(args.limit)),
        }
    else:
        parser.error(f"Unknown command: {args.command}")
        return 1

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
