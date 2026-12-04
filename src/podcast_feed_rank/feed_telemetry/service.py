"""M7 信息流全链路重排编排、版本传播与审计持久化服务门面。"""

from __future__ import annotations

from typing import Any

from podcast_feed_rank.core.feed_store import FeedStore, PolicyRecord
from podcast_feed_rank.creator_floor.contracts import CreatorFloorPolicy
from podcast_feed_rank.creator_floor.service import CreatorFloorService
from podcast_feed_rank.feed_telemetry.audit_tracker import build_audit_receipt
from podcast_feed_rank.feed_telemetry.contracts import (
    FeedAuditReceipt,
    FeedPipelineResponse,
)
from podcast_feed_rank.freshness_decay.contracts import FreshnessPolicy, PodcastEpisode
from podcast_feed_rank.freshness_decay.service import FreshnessDecayService
from podcast_feed_rank.ips_ctr_model.contracts import IpsModelPolicy, IpsRankBatchItem
from podcast_feed_rank.ips_ctr_model.service import IpsCtrModelService
from podcast_feed_rank.listener_context.contracts import ListenerContextRequest
from podcast_feed_rank.listener_context.service import ListenerContextService
from podcast_feed_rank.prob_calibrator.contracts import CalibrationPolicy
from podcast_feed_rank.prob_calibrator.service import ProbCalibratorService
from podcast_feed_rank.topic_scatter.contracts import TopicScatterPolicy
from podcast_feed_rank.topic_scatter.service import TopicScatterService


class FeedTelemetryService:
    """编排 M1..M6 执行并签发落库 FeedAuditReceipt，保障策略版本跨模块一致传播。"""

    def __init__(self, store: FeedStore, policy_id: str = "podcast_feed_default") -> None:
        self._store = store
        self._policy_id = policy_id
        self._listener_svc = ListenerContextService(store)
        self._freshness_svc = FreshnessDecayService(store, policy_id=policy_id)
        self._ips_svc = IpsCtrModelService(store, policy_id=policy_id)
        self._calib_svc = ProbCalibratorService(store, policy_id=policy_id)
        self._scatter_svc = TopicScatterService(store, policy_id=policy_id)
        self._floor_svc = CreatorFloorService(store, policy_id=policy_id)

    def get_active_policy(self) -> PolicyRecord:
        return self._store.get_active_policy(self._policy_id)

    def update_rerank_policy(
        self,
        new_policy_version: str,
        overrides: dict[str, Any],
        expected_lock_version: int,
    ) -> PolicyRecord:
        return self._store.update_policy(
            policy_id=self._policy_id,
            new_policy_version=new_policy_version,
            overrides=overrides,
            expected_lock_version=expected_lock_version,
        )

    def _resolve_episodes(self, request: ListenerContextRequest) -> list[PodcastEpisode]:
        if request.candidate_episode_ids:
            raw = self._store.get_episodes_by_ids(list(request.candidate_episode_ids))
        else:
            raw = self._store.list_all_episodes()
        return [PodcastEpisode.from_dict(item) for item in raw]

    def execute_feed_request(
        self,
        request: ListenerContextRequest,
        commit_state: bool = True,
        relevance_scale: float = 1.0,
        freshness_scale: float = 1.0,
    ) -> FeedPipelineResponse:
        policy_rec = self._store.get_active_policy(self._policy_id)
        freshness_pol = FreshnessPolicy.from_config(policy_rec.config, policy_rec.policy_version)
        ips_pol = IpsModelPolicy.from_config(policy_rec.config, policy_rec.policy_version)
        calib_pol = CalibrationPolicy.from_config(policy_rec.config, policy_rec.policy_version)
        scatter_pol = TopicScatterPolicy.from_config(policy_rec.config, policy_rec.policy_version)
        floor_pol = CreatorFloorPolicy.from_config(policy_rec.config, policy_rec.policy_version)

        episodes = self._resolve_episodes(request)
        profile = self._listener_svc.build_profile(request)
        freshness_out = self._freshness_svc.evaluate_candidates(
            episodes=episodes,
            request_ts=request.request_ts,
            policy=freshness_pol,
        )
        ips_out = self._ips_svc.score_single(
            profile=profile,
            freshness_items=freshness_out.kept,
            policy=ips_pol,
        )
        calib_out = self._calib_svc.calibrate_ranking(
            ranking=ips_out,
            policy=calib_pol,
        )
        scatter_out = self._scatter_svc.rerank_candidates(
            candidates=calib_out.kept,
            feed_size=request.feed_size,
            policy=scatter_pol,
            relevance_scale=relevance_scale,
            freshness_scale=freshness_scale,
        )
        floor_out = self._floor_svc.apply_floor_and_commit(
            scatter_outcome=scatter_out,
            policy=floor_pol,
            commit_ledger=commit_state,
            scatter_policy=scatter_pol,
        )

        receipt = build_audit_receipt(
            policy_id=policy_rec.policy_id,
            policy_version=policy_rec.policy_version,
            policy_lock_version=policy_rec.lock_version,
            input_candidate_count=len(episodes),
            profile=profile,
            freshness=freshness_out,
            ips_ranking=ips_out,
            calibration=calib_out,
            scatter=scatter_out,
            floor=floor_out,
            scatter_policy=scatter_pol,
        )

        if commit_state:
            exposure_rows = [
                {
                    "request_id": request.request_id,
                    "listener_id": request.listener_id,
                    "episode_id": slot.episode_id,
                    "creator_id": slot.creator_id,
                    "topic": slot.topic,
                    "rank_position": slot.rank_position,
                    "is_floor_slot": slot.is_floor_slot,
                    "policy_version": policy_rec.policy_version,
                    "request_ts": request.request_ts,
                }
                for slot in floor_out.final_slots
            ]
            self._store.record_exposures(exposure_rows)
            self._store.save_telemetry_receipt(receipt.to_dict())

        return FeedPipelineResponse(
            request_id=request.request_id,
            listener_id=request.listener_id,
            policy_version=policy_rec.policy_version,
            policy_lock_version=policy_rec.lock_version,
            feed_items=tuple(slot.to_dict() for slot in floor_out.final_slots),
            listener_profile=profile.to_dict(),
            audit_receipt=receipt,
        )

    def execute_batch_requests(
        self,
        requests: list[ListenerContextRequest],
        commit_state: bool = True,
    ) -> list[FeedPipelineResponse]:
        """批量执行多条听众请求，精排阶段走批推理接口并保障批查询不变性。"""
        if not requests:
            return []
        policy_rec = self._store.get_active_policy(self._policy_id)
        freshness_pol = FreshnessPolicy.from_config(policy_rec.config, policy_rec.policy_version)
        ips_pol = IpsModelPolicy.from_config(policy_rec.config, policy_rec.policy_version)
        calib_pol = CalibrationPolicy.from_config(policy_rec.config, policy_rec.policy_version)
        scatter_pol = TopicScatterPolicy.from_config(policy_rec.config, policy_rec.policy_version)
        floor_pol = CreatorFloorPolicy.from_config(policy_rec.config, policy_rec.policy_version)

        profiles = [self._listener_svc.build_profile(req) for req in requests]
        episodes_per_req = [self._resolve_episodes(req) for req in requests]
        freshness_per_req = [
            self._freshness_svc.evaluate_candidates(eps, req.request_ts, policy=freshness_pol)
            for req, eps in zip(requests, episodes_per_req)
        ]

        batch_items = [
            IpsRankBatchItem(profile=prof, freshness_items=fresh.kept)
            for prof, fresh in zip(profiles, freshness_per_req)
        ]
        ips_results = self._ips_svc.score_batch(batch_items, policy=ips_pol)

        responses: list[FeedPipelineResponse] = []
        for req, prof, eps, fresh, ips_out in zip(
            requests, profiles, episodes_per_req, freshness_per_req, ips_results
        ):
            calib_out = self._calib_svc.calibrate_ranking(ips_out, policy=calib_pol)
            scatter_out = self._scatter_svc.rerank_candidates(
                calib_out.kept, feed_size=req.feed_size, policy=scatter_pol
            )
            floor_out = self._floor_svc.apply_floor_and_commit(
                scatter_out,
                policy=floor_pol,
                commit_ledger=commit_state,
                scatter_policy=scatter_pol,
            )
            receipt = build_audit_receipt(
                policy_id=policy_rec.policy_id,
                policy_version=policy_rec.policy_version,
                policy_lock_version=policy_rec.lock_version,
                input_candidate_count=len(eps),
                profile=prof,
                freshness=fresh,
                ips_ranking=ips_out,
                calibration=calib_out,
                scatter=scatter_out,
                floor=floor_out,
                scatter_policy=scatter_pol,
            )
            if commit_state:
                exposure_rows = [
                    {
                        "request_id": req.request_id,
                        "listener_id": req.listener_id,
                        "episode_id": slot.episode_id,
                        "creator_id": slot.creator_id,
                        "topic": slot.topic,
                        "rank_position": slot.rank_position,
                        "is_floor_slot": slot.is_floor_slot,
                        "policy_version": policy_rec.policy_version,
                        "request_ts": req.request_ts,
                    }
                    for slot in floor_out.final_slots
                ]
                self._store.record_exposures(exposure_rows)
                self._store.save_telemetry_receipt(receipt.to_dict())

            responses.append(
                FeedPipelineResponse(
                    request_id=req.request_id,
                    listener_id=req.listener_id,
                    policy_version=policy_rec.policy_version,
                    policy_lock_version=policy_rec.lock_version,
                    feed_items=tuple(slot.to_dict() for slot in floor_out.final_slots),
                    listener_profile=prof.to_dict(),
                    audit_receipt=receipt,
                )
            )
        return responses

    def list_recent_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._store.list_telemetry_receipts(limit=limit)

    def summarize_receipt(self, receipt: FeedAuditReceipt) -> dict[str, Any]:
        return {
            "receipt_id": receipt.receipt_id,
            "policy_version": receipt.policy_version,
            "quota_conserved": receipt.quota_conserved,
            "version_lineage_consistent": receipt.version_lineage_consistent,
            "ece_delta": round(receipt.ece_after - receipt.ece_before, 6),
            "total_dropped": receipt.expired_news_dropped + receipt.ood_rejected_dropped,
        }
