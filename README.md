> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 播客音频信息流精排与题材打散时效重排引擎（podcast_feed_rank）

纯 Python 3.11 标准库实现的播客音频信息流推荐精排与重排引擎，覆盖严格时间点（Point-in-Time）特征拼装、半开时间窗时效衰减、首屏位置倾向 IPS 逆概率去偏、温度缩放与 PAVA 保序概率校准、异构分数 RRF 校准融合、滑窗 MMR 题材/主播打散、新锐主播冷启动窗口感知保量配额（零违规优先、最小违规兜底）最大余额守恒切分 + 乐观锁账本扣减，以及基于 SQLite WAL 乐观锁的跨模块策略版本传播与多阶段折损审计。

## 架构概览

```
听众信息流请求
  ├── M1 listener_context  (SQLite PIT 历史完播特征，防未来穿越)
  ├── M2 freshness_decay   (半开时间窗 [start, end) 衰减、突发加权、过期快讯剔除)
  ▼
  ├── M3 ips_ctr_model     (位置倾向 IPS 去偏精排、稳定 Softmax/LogSumExp、批不变推理)
  ▼
  ├── M4 prob_calibrator   (温度缩放 + PAVA 保序校准降低 ECE、低质 OOD 拒推标记)
  ▼
  ├── M5 topic_scatter     (相关性/时效 RRF 秩融合 + 题材与主播滑窗 MMR 打散)
  ▼
  ├── M6 creator_floor     (新锐主播冷启动保量配额最大余额守恒切分 + 乐观锁账本扣减)
  ▼
  └── M7 feed_telemetry    (策略版本链路核验、配额守恒校验、多阶段折损审计单落库)
```

## 快速开始（纯 Python 3.11 标准库，零外部依赖）

### 1. 运行全量单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 演示与降级演练

```bash
# 标准信息流精排重排 + 策略版本更新传播演示
PYTHONPATH=src python3 -m podcast_feed_rank.cli demo

# 脏数据与降级演练（未来穿越日志、±300 极端 Logits、低质 OOD 单集、过期快讯、陈旧版本冲突）
PYTHONPATH=src python3 -m podcast_feed_rank.cli degraded

# 查询新锐主播配额账本与最近审计单
PYTHONPATH=src python3 -m podcast_feed_rank.cli quota-status

# 按乐观锁版本更新策略并执行单条请求排序
PYTHONPATH=src python3 -m podcast_feed_rank.cli update-policy --policy-file sample_data/policy_update_pack.json
PYTHONPATH=src python3 -m podcast_feed_rank.cli rank --listener-id u_commute_01 --feed-size 8
```

### 3. 启动 HTTP 诊断与重排服务

```bash
PYTHONPATH=src python3 -m podcast_feed_rank.server --host 0.0.0.0 --port 8000
```

或使用 Docker Compose（宿主端口 `18210` 映射至容器 `8000`）：

```bash
docker compose up --build
curl http://127.0.0.1:18210/healthz
curl http://127.0.0.1:18210/routes
```

## 文档索引

- 深度模块架构与陷阱登记：[docs/DEPTH.md](docs/DEPTH.md)
- 数据契约、SQLite 表结构与接口规范：[docs/SPEC.md](docs/SPEC.md)
