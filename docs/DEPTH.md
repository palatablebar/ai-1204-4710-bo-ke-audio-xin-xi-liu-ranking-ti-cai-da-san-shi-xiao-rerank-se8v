# 工程深度与陷阱登记（podcast_feed_rank）

- 项目名称：播客音频信息流精排与题材打散时效重排引擎
- 领域：AI/ML - 搜索与推荐
- 规模：精简
- 形态：纯后端（CLI + 标准库 HTTP 诊断 API，零第三方依赖）
- 持久化状态：SQLite WAL（`rerank_policies` / `creator_floor_ledgers` / `episodes` / `listener_completion_logs` / `exposure_history` / `feed_telemetry_receipts`）

## 功能模块

| 编号 | 模块名称 | 业务职责 | 核心文件 | 独立测试 |
| --- | --- | --- | --- | --- |
| M1 | `listener_context` | 听众收听场景解析、历史完播衰减聚合与严格 Point-in-Time 防穿越特征拼装 | `src/podcast_feed_rank/listener_context/contracts.py` `src/podcast_feed_rank/listener_context/pit_assembler.py` `src/podcast_feed_rank/listener_context/service.py` | `tests/test_listener_context.py` |
| M2 | `freshness_decay` | 单集发布时效分段半开时间窗 `[start, end)` 衰减、热点突发加权、时钟超前保护与过期新闻剔除 | `src/podcast_feed_rank/freshness_decay/contracts.py` `src/podcast_feed_rank/freshness_decay/decay_window.py` `src/podcast_feed_rank/freshness_decay/service.py` | `tests/test_freshness_decay.py` |
| M3 | `ips_ctr_model` | 首屏曝光位置倾向 IPS 逆概率去偏精排、极端 Logits 数值稳定 Softmax/LogSumExp 与严格批不变推理 | `src/podcast_feed_rank/ips_ctr_model/contracts.py` `src/podcast_feed_rank/ips_ctr_model/propensity_ranker.py` `src/podcast_feed_rank/ips_ctr_model/service.py` | `tests/test_ips_ctr_model.py` |
| M4 | `prob_calibrator` | 完播率概率黄金分割温度缩放、PAVA 单调保序校准、多桶 ECE 度量与异常低质 OOD 单集拒推标记 | `src/podcast_feed_rank/prob_calibrator/contracts.py` `src/podcast_feed_rank/prob_calibrator/temp_isotonic.py` `src/podcast_feed_rank/prob_calibrator/service.py` | `tests/test_prob_calibrator.py` |
| M5 | `topic_scatter` | 异构精排相关性与时效分 RRF 秩校准融合、题材/主播滑窗硬约束与 MMR 多样性打散重排 | `src/podcast_feed_rank/topic_scatter/contracts.py` `src/podcast_feed_rank/topic_scatter/mmr_rrf_reranker.py` `src/podcast_feed_rank/topic_scatter/service.py` | `tests/test_topic_scatter.py` |
| M6 | `creator_floor` | 新锐主播冷启动保量配额最大余额法（Hamilton）精确守恒切分、坑位注入与乐观锁账本扣减 | `src/podcast_feed_rank/creator_floor/contracts.py` `src/podcast_feed_rank/creator_floor/quota_allocator.py` `src/podcast_feed_rank/creator_floor/service.py` | `tests/test_creator_floor.py` |
| M7 | `feed_telemetry` | 全链路策略版本一致传播追踪、配额守恒核验、多阶段候选折损漏斗与审计单落库 | `src/podcast_feed_rank/feed_telemetry/contracts.py` `src/podcast_feed_rank/feed_telemetry/audit_tracker.py` `src/podcast_feed_rank/feed_telemetry/service.py` | `tests/test_feed_telemetry.py` |

## 陷阱登记

| 编号 | 陷阱描述 | 处理位置 | 测试 |
| --- | --- | --- | --- |
| TRAP-23 | 单集时效分段衰减采用半开时间窗 `[start, end)`，相邻分段严格连续不重复不遗漏 | `src/podcast_feed_rank/freshness_decay/decay_window.py` | `tests/test_freshness_decay.py::TestFreshnessDecay::test_half_open_window_exact_boundaries_trap23` `tests/test_freshness_decay.py::TestFreshnessDecay::test_rejects_overlapping_or_gapped_windows_trap23` |
| TRAP-24 | 新锐主播保量曝光配额按权重切分采用最大余额法（Hamilton），含容量封顶再分配，舍入后总坑位精确守恒 | `src/podcast_feed_rank/creator_floor/quota_allocator.py` | `tests/test_creator_floor.py::TestCreatorFloor::test_largest_remainder_exact_slot_conservation_trap24` `tests/test_creator_floor.py::TestCreatorFloor::test_largest_remainder_redistributes_when_capacity_capped_trap24` |
| TRAP-26 | 配额账本与重排策略更新采用 SQLite 乐观锁版本号，校验 `WHERE version = ?` 拒绝陈旧提交覆盖 | `src/podcast_feed_rank/core/feed_store.py` `src/podcast_feed_rank/creator_floor/service.py` | `tests/test_creator_floor.py::TestCreatorFloor::test_optimistic_lock_rejects_stale_ledger_consume_and_refill_trap26` `tests/test_feed_telemetry.py::TestFeedTelemetry::test_policy_update_optimistic_lock_rejects_stale_version_trap26` |
| TRAP-31 | 精排打分 Softmax/LogSumExp 与 Sigmoid 对极端 Logits ±300/±500 执行最大值平移与下溢保护，全量输出有限无 NaN/Inf | `src/podcast_feed_rank/ips_ctr_model/propensity_ranker.py` | `tests/test_ips_ctr_model.py::TestIpsCtrModel::test_extreme_logits_softmax_logsumexp_stability_trap31` `tests/test_ips_ctr_model.py::TestIpsCtrModel::test_extreme_logit_episodes_end_to_end_scoring_trap31` |
| TRAP-42 | 听众历史完播率特征严格按请求时刻 `event_ts <= request_ts` 执行 Point-in-Time 回溯，修改未来收听记录绝不改变当前特征 | `src/podcast_feed_rank/listener_context/pit_assembler.py` `src/podcast_feed_rank/core/feed_store.py` | `tests/test_listener_context.py::TestListenerContext::test_pit_ignores_future_completion_logs_trap42` `tests/test_listener_context.py::TestListenerContext::test_pit_vs_naive_leaky_counterexample_trap42` |
| TRAP-44 | 未校准完播率概率经黄金分割温度缩放与 PAVA 保序校准降低 ECE，并对分布外异常低质或低置信单集触发拒推标记 | `src/podcast_feed_rank/prob_calibrator/temp_isotonic.py` | `tests/test_prob_calibrator.py::TestProbCalibrator::test_temperature_scaling_reduces_ece_on_overconfident_predictions_trap44` `tests/test_prob_calibrator.py::TestProbCalibrator::test_ood_corrupted_audio_episode_triggers_rejection_flag_trap44` |
| TRAP-50 | 首屏曝光位置 IPS 逆概率去偏精排与异构相关性/时效分 RRF 校准融合，任意正倍数缩放一路分数不改变融合排序 | `src/podcast_feed_rank/ips_ctr_model/propensity_ranker.py` `src/podcast_feed_rank/topic_scatter/mmr_rrf_reranker.py` | `tests/test_ips_ctr_model.py::TestIpsCtrModel::test_ips_debiasing_lifts_low_position_organic_hit_trap50` `tests/test_topic_scatter.py::TestTopicScatter::test_rrf_fusion_scale_invariance_trap50` |
| TRAP-53 | 单条听众请求与批量拼批推理输出评分、LogSumExp 与排序逐项一致（Batch Invariance），且不受候选输入顺序扰动 | `src/podcast_feed_rank/ips_ctr_model/propensity_ranker.py` `src/podcast_feed_rank/feed_telemetry/service.py` | `tests/test_ips_ctr_model.py::TestIpsCtrModel::test_batch_invariance_matches_single_request_exact_trap53` `tests/test_feed_telemetry.py::TestFeedTelemetry::test_batch_execution_matches_single_execution_on_dry_run_trap53` |
| TRAP-54 | 新锐保量坑位注入必须与题材/作者滑窗联动：优先选择零违规可替换槽位，仅当无零违规槽位时才放宽到最小违规槽位并逐槽记账；死守零违规会让名额落空，无视窗口强插尾部会把同类节目重新挤在一起 | `src/podcast_feed_rank/creator_floor/quota_allocator.py` `src/podcast_feed_rank/topic_scatter/mmr_rrf_reranker.py` | `tests/test_creator_floor.py::TestCreatorFloor::test_floor_injection_respects_topic_and_creator_windows` `tests/test_creator_floor.py::TestCreatorFloor::test_floor_injection_relaxes_only_when_no_zero_violation_slot` |
| TRAP-55 | 审计单放宽计数必须对保量插入后的实际序列重放滑窗得到，沿用 M5 阶段旧计数会漏报注入新增的同类相邻；无候选落位的名额不扣减账本，对账计划收敛到真实服务量，保证服务量==扣减量==生效配额 | `src/podcast_feed_rank/feed_telemetry/audit_tracker.py` `src/podcast_feed_rank/creator_floor/quota_allocator.py` | `tests/test_feed_telemetry.py::TestFeedTelemetry::test_receipt_relaxed_count_matches_actual_final_sequence` `tests/test_creator_floor.py::TestCreatorFloor::test_unmet_quota_is_not_forced_and_not_deducted` |

## 模块依赖有向无环图（DAG）

- `core/feed_store.py` -> 仅依赖 Python 3.11 标准库
- `listener_context` (M1) -> `core`
- `freshness_decay` (M2) -> `core`
- `ips_ctr_model` (M3) -> `core`, `listener_context.contracts`, `freshness_decay.contracts`
- `prob_calibrator` (M4) -> `core`, `ips_ctr_model.contracts`
- `topic_scatter` (M5) -> `core`, `prob_calibrator.contracts`
- `creator_floor` (M6) -> `core`, `topic_scatter.contracts`
- `feed_telemetry` (M7) -> `core`, M1..M6 的公开 `contracts` 与 `service`
