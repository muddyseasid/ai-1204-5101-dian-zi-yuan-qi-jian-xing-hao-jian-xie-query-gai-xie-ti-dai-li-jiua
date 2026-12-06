# 系统契约与接口规范 (`SPEC.md`)

## 1. 架构与模块依赖拓扑（严格 DAG）

系统采用 7 个物理隔离的领域子包与 1 个共享 WAL 基础设施模块（`core/wal_registry.py`），跨模块导入严格限制在公开门面（`__init__.py`、`contracts.py`、`service.py`），无任何循环依赖或私有引擎穿透：

```text
M1 part_tokenizer ──▶ M2 package_normalizer ──┐
                                              ├──▶ M3 bom_synonym_graph ──▶ M4 eol_compliance_gate ──▶ M5 temp_grade_ranker ──┐
M6 lexicon_release_ctrl ──────────────────────┴──────────────┴───────────────────────┘                                        ├──▶ M7 rewrite_audit_log
```

## 2. 跨模块状态与词典世代传播链路

1. **发布提交（M6 `lexicon_release_ctrl`）**：在 SQLite WAL 事务（`BEGIN IMMEDIATE`）内校对 `expected_version`，通过乐观锁后写入新世代记录与规范化 `config_hash`（覆盖排序后的同义边、EOL 规则、温标与拒识策略及世代号）。
2. **下游绑定与缓存失效（M3 `bom_synonym_graph` & M4 `eol_compliance_gate` & M5 `temp_grade_ranker`）**：执行改写与合规检查时比对当前 `EditionSnapshot` 的 `(edition_id, config_hash)`；一旦发生漂移立即清空陈旧缓存、重编译内存图/规则表/排序缓存，并累加 `invalidations` 计数。M5 排序结果与 `ConfidenceBand` 置信带同样按 `(edition_id, config_hash, 查询/候选签名)` 缓存，车规温区规则（`temp_grade_rules`）或排序策略随词典换版后必须失效重算。
3. **台账落盘与回放核验（M7 `rewrite_audit_log`）**：将 `edition_id`、`edition_version`、`config_hash`、`input_hash`、`output_hash`、拦截单列表与改写树写入 WAL 审计表，支持同版本确定性回放校验与跨版本拦截差异对比。

## 3. 核心数据契约

### 3.1 `PartToken`（M1 输出）

| 字段 | 类型 | 约束与不变量 |
| --- | --- | --- |
| `raw_surface` | `str` | 必须满足 `raw_query[char_start:char_end] == raw_surface` |
| `normalized_text` | `str` | 全角/连字归一化后的标准串 |
| `char_start`, `char_end` | `int` | 原文 Unicode 码点区间，单调不重叠 |
| `byte_start`, `byte_end` | `int` | 原文 UTF-8 字节区间，解码后等于 `raw_surface` |
| `kind` | `TokenKind` | `MPN_CORE` / `CAPACITANCE` / `RESISTANCE` / `INDUCTANCE` / `VOLTAGE` / `PACKAGE` / `DIELECTRIC` / `TEMP_RANGE` 等 |

### 3.2 `NormalizedPartQuery`（M2 输出）

- 统一封装代码：`2012M -> 0805`、`1608M -> 0603`、`SOP8/SO-8 -> SOIC-8`、`LQFP48 -> LQFP-48`。
- 统一电学值：`0.1uF` / `100nF` / `104K` 归一至 `100nF`（SI `1e-7 F`）；`4K7` / `4.7kΩ` 归一至 `4.7kOHM`；`2R2`（电感语境）归一至 `2.2uH`。
- 功率/电流额定归一：`2W` / `500mW` 归一至 SI 瓦（`power_rating.si_value`，`2W -> 2.0`），`500mA` / `3A` / `10uA` 归一至 SI 安培（`current_rating.si_value`，`500mA -> 0.5`）；两类令牌计入词元覆盖率，不再按未知处理。
- 统一温区等级：`COMMERCIAL (0..70C) < INDUSTRIAL (-40..85C) < AUTOMOTIVE_G1 (-40..125C) < MILITARY (-55..125C)`。词典世代可携带 `temp_grade_rules`（关键词与阈值边界），入口归一化时按当前 `EditionSnapshot` 的规则解析；规则缺失时回退内置阈值表。

### 3.2.1 额定维度有效匹配与向上放宽（M3）

- 规格节点 ID（如 `IND:2512:2.2uH:2W:500mA`、`RES:2512:10mOHM:1%:2W:500mA`、`CAP:0805:100nF:100V:X7R`）由 `SpecSignature` 逐段复用 M2 的 SI 解析器解码；固定维度（家族/封装/主值/容差/介质）必须一致。
- 额定维度（`voltage_v` / `power_w` / `current_a`）采用**向上兼容**：候选额定 ≥ 请求额定即计为有效匹配，严格更高者记录为 `RATING_RELAXED` 并给出 `RatingDimensionGap`；候选额定更低（耐压/功率/电流降级）直接拒绝并计入 `pruned_by_rating_guard`。
- 放宽种子受 `max_relaxed_spec_seeds` 上限、`rating_relaxation_seed_decay` 种子衰减、每跳 `beam_width` 与 `max_total_candidates` 约束；放宽路径候选在 M5 另按放宽维度施加 `rating_relaxation_penalty`，防止候选洪泛稀释校准。
- 车规诉求（查询等级为 `AUTOMOTIVE_G1` 等）下，最终排序以等级充分性为**主键分层**（车规/军品兼容层 > 等级未知层 > 工业/商业不足层）；工业料可保留在改写树与终排中，但不得排在车规料之前。

### 3.3 `ComplianceInterceptTicket`（M4 停产禁用拦截单）

- 时间窗采用 UTC 半开区间 `[effective_from_utc, effective_until_utc)`；带偏移时间戳（如 `+08:00`）先换算至 UTC 再比较。
- 多规则重叠按严重度排序：`PROHIBITED > EOL > ROHS_RESTRICTED > NRND > ACTIVE`。

### 3.4 `RankingResult`（M5 校准与拒识决策）

- `ACCEPT`：满足非 OOD 条件且 `top_probability >= min_accept_probability`，多候选时满足 `top_margin >= min_margin_for_accept`。
- `ABSTAIN_LOW_CONFIDENCE`：域内有效查询但候选分差过小或置信度不足。
- `REJECT_OOD`：候选为空、词元覆盖率低于 `min_token_coverage`、最高原始 Logit 低于 `min_raw_logit` 或自由能高于 `max_free_energy`。
- 排序键为 `(车规等级层, 校准概率, 原始 Logit, part_code)`：车规诉求下等级不足的工业/商业候选即使图权重更高也只能位于车规候选之后；每个候选携带 `relaxed_dimensions` 标注向上放宽维度。
- `confidence_band` 给出基于归一化熵的确定性置信带（`lower_bound/upper_bound/band_width`）；M5 服务维护 `RankerCacheTelemetry`（hits/misses/invalidations/entries），换版即失效重算。

## 4. HTTP 诊断与业务 API 路由

服务基于 `http.server.ThreadingHTTPServer`，支持 `--host`、`--port`（支持 `0` 动态端口）、`--db`、`--policy`、`--seed` 参数：

| 方法 | 路径 | 所属模块 | 说明 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 系统 | 返回 WAL 模式、当前活跃词典世代及 `config_hash` |
| `GET` | `/routes` | 系统 | 返回全部可用端点清单 |
| `POST` | `/api/v1/tokenize` | M1 | 切分查询并返回字符/字节 Offset 不变量核验 |
| `POST` | `/api/v1/normalize` | M2 | 返回规范化规格键与等价签名 |
| `POST` | `/api/v1/expand` | M3 | 返回受控束搜索改写树、环报告与缓存遥测 |
| `POST` | `/api/v1/compliance/check` | M4 | 返回放行候选与停产/RoHS 拦截单 |
| `POST` | `/api/v1/rank` | M5 | 返回温度校准概率分布与 OOD 判定 |
| `POST` | `/api/v1/rewrite` | 全链路 | 执行 M1→M7 完整改写并落盘审计台账 |
| `GET` | `/api/v1/editions` | M6 | 查询词典世代历史与灰度切流指针 |
| `POST` | `/api/v1/editions/release` | M6 | 乐观锁提交新词典世代（版本冲突返回 HTTP 409） |
| `POST` | `/api/v1/editions/canary` | M6 | 调整灰度切流比例与目标世代 |
| `GET` | `/api/v1/audit/records` | M7 | 按世代/请求号/决策检索改写台账 |
| `POST` | `/api/v1/audit/replay` | M7 | 触发跨版本回放核验并返回差异摘要 |

## 5. CLI 子命令

- `demo`：运行 `sample_data/bom_queries_normal.json` 并核验同版本确定性回放。
- `degraded`：运行 `sample_data/bom_queries_degraded.json` 验证异常降级、全角映射、跨时区拦截与 OOD 拒识。
- `rewrite`：单条查询改写。
- `release-edition`：读取 JSON 词典文件并按 `--expected-version` 乐观锁发布（冲突退出码 `2`）。
- `replay`：跨世代回放并支持 `--export` 原子 JSON 导出。
- `serve`：启动 HTTP 服务。
