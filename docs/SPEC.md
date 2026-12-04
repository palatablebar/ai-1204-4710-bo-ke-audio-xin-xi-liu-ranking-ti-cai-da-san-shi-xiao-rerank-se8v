# 播客音频信息流精排与重排契约规范（SPEC）

## 1. 数据流与状态持久化

系统采用 SQLite WAL（Write-Ahead Logging）作为跨模块共享状态层，定义位于 `src/podcast_feed_rank/core/feed_store.py`：

| 表名 | 主键 | 核心字段 | 用途 |
| --- | --- | --- | --- |
| `rerank_policies` | `policy_id` | `policy_version`, `lock_version`, `config_json`, `updated_at` | 存储当前生效重排策略及乐观锁版本号 |
| `creator_floor_ledgers` | `creator_id` | `creator_name`, `tier`, `weight`, `allocated_impressions`, `remaining_impressions`, `version` | 存储新锐主播保量曝光配额与乐观锁版本 |
| `episodes` | `episode_id` | `payload_json`, `publish_ts`, `topic`, `creator_id` | 存储播客单集元数据与历史曝光统计 |
| `listener_completion_logs` | `log_id` | `listener_id`, `episode_id`, `topic`, `creator_id`, `event_ts`, `listened_sec`, `duration_sec`, `completed`, `scene` | 存储听众带时间戳的收听完播日志，支持 `event_ts <= request_ts` 严格 PIT 索引查询 |
| `exposure_history` | `exposure_id` | `request_id`, `listener_id`, `episode_id`, `creator_id`, `topic`, `rank_position`, `is_floor_slot`, `policy_version`, `request_ts` | 记录每次推荐结果曝光轨迹 |
| `feed_telemetry_receipts` | `receipt_id` | `request_id`, `listener_id`, `policy_version`, `policy_lock_version`, `quota_conserved`, `receipt_json`, `created_ts` | 持久化全链路审计单与多阶段折损指标 |

## 2. 跨模块状态传播规则

1. **策略版本更新传播**：当通过 `FeedTelemetryService.update_rerank_policy`、`cli update-policy` 或 `POST /api/policy/update` 更新策略时，SQLite 校验 `WHERE policy_id = ? AND lock_version = ?` 并将 `lock_version` 原子加 1。下一次信息流请求从 SQLite 读取最新策略，顺序传播至 `freshness_decay` -> `ips_ctr_model` -> `prob_calibrator` -> `topic_scatter` -> `creator_floor` -> `feed_telemetry`，审计单通过 `version_lineage_consistent` 校验全链路版本一致。
2. **配额耗尽与充值传播**：每次请求在 `creator_floor` 执行事务性批量扣减（`BEGIN IMMEDIATE` + 乐观锁校验）。当某新锐主播 `remaining_impressions` 归零，后续请求读取 SQLite 账本时自动将其记入 `exhausted_creators`，不再分配保量坑位；通过 `POST /api/quotas/refill` 充值后立即恢复保量资格。

## 3. 核心算法不变式

- **PIT 时间点不变式（TRAP-42）**：对请求时刻 `T`，仅允许 `event_ts <= T` 的记录参与聚合；任意新增或修改 `event_ts > T` 的记录不得改变 `ListenerProfile` 任一字段（除 `future_events_ignored` 计数）。
- **半开窗口分区不变式（TRAP-23）**：所有衰减窗 `[start_hour, end_hour)` 必须覆盖 `[0, +inf)`，满足 `windows[i].end_hour == windows[i+1].start_hour`，任意非负单集年龄恰好命中唯一分段。
- **极端数值稳定不变式（TRAP-31）**：对任意有限浮点 logits（含 ±300、±500），`stable_logsumexp`、`stable_softmax` 与 `stable_sigmoid` 均满足结果有限、无溢出且权重和为 1。
- **批查询不变式（TRAP-53）**：`score_single` 与 `score_batch` 对同一请求产生比特级一致的 `raw_logit`、`raw_completion_prob`、`softmax_weight` 与候选排序。
- **概率校准与 OOD 守门不变式（TRAP-44）**：温度缩放（黄金分割 NLL 最小化）与 PAVA 保序融合降低校准集 ECE；对低信噪比、异常时长或低校准概率单集置 `ood_rejected=True` 并隔离出重排主池。
- **RRF 通道缩放不变式（TRAP-50）**：RRF 仅基于校准相关性排名与时效排名计算 `w_rel / (k + r_rel) + w_fresh / (k + r_fresh)`，对任一通道乘以任意正倍数不改变融合排序。
- **最大余额法守恒不变式（TRAP-24）**：对目标保量坑位数 `K` 与有效可用容量总和 `C`，分配结果严格满足 `sum(allocations.values()) == min(K, C)` 且不超过各主播余量上限。
- **保量注入窗口联动不变式（TRAP-54）**：保量候选替换槽位时复用 M5 滑窗语义（`window_size-1` 个前驱内同题材/同作者命中上限），优先选择零违规且最靠前的可替换槽位（索引不低于 `min_slot_position-1`）；仅当不存在零违规槽位时才放宽到违规数最小的槽位，并在该插槽置 `floor_relaxed_window=true`。无候选或无可替换槽位导致的名额落空不强制占槽、不扣减账本。
- **审计回执与实际序列一致不变式（TRAP-55）**：审计单的 `scatter_relaxed_steps`/`final_relaxed_steps` 与 `final_window_violation_slots` 必须由保量插入后的最终序列重放滑窗计算，禁止沿用 M5 阶段旧放宽计数；配额守恒三角严格成立 `floor_served_slots == sum(ledger_decrements) == sum(quota_allocations) == floor_effective_slots`。同一 `ScatterOutcome` 重跑注入为纯函数，序列与扣减完全一致，不重复扣减。
- **乐观锁防覆盖不变式（TRAP-26）**：策略与配额账本更新携带陈旧版本号时必须抛出 `OptimisticLockError`（HTTP 接口映射为 `409 Conflict`），不修改既有数据。

## 4. HTTP 接口契约

| 方法 | 路径 | 说明 | 关键状态码 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 服务存活、SQLite WAL 状态与当前策略版本 | `200` |
| `GET` | `/routes` | 列出所有已注册路由 | `200` |
| `GET` | `/api/policy` | 获取当前生效重排策略完整配置 | `200` |
| `POST` | `/api/policy/update` | 乐观锁更新策略版本与参数覆盖 | `200` / `400` / `409` |
| `GET` | `/api/quotas` | 查询新锐主播保量配额账本快照 | `200` |
| `POST` | `/api/quotas/refill` | 乐观锁补充新锐主播曝光配额 | `200` / `400` / `409` |
| `POST` | `/api/feed/rank` | 执行单条听众请求信息流精排与重排 | `200` / `400` / `409` |
| `POST` | `/api/feed/rank-batch` | 批量执行听众请求批不变重排 | `200` / `400` / `409` |
| `GET` | `/api/telemetry/receipts` | 按时间倒序查询审计单（支持 `?limit=N`） | `200` |

## 5. CLI 子命令规范

- `demo`：重置临时状态，演示批量重排、策略升级传播及配额账本变化。
- `degraded`：载入脏数据样例（未来日志、±300 极端 Logit、低质 OOD、时钟超前、过期快讯与陈旧锁冲突），输出完整降级审计单。
- `update-policy`：通过 `--policy-file` 或 `--new-version` / `--expected-version` / `--overrides-json` 乐观锁更新策略。
- `rank`：按 `--request-file` 或命令行参数执行单条听众请求排序（支持 `--dry-run`）。
- `quota-status`：输出当前策略版本、主播账本余量与最近审计单。
