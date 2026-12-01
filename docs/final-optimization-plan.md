# TileInfer 最终结构优化方案

> 日期：2026-11-20  
> 状态：P0–P4 的代码迁移已实施（2026-11-20 至 2026-11-23）；P4 文档收口仍有欠账。
> **2026-12-01 目标调整**：默认决策策略改为 `tileinfer_first`，允许对厂商已支持的能力做
> 性能替换；准入见 [`extending.md`](extending.md) §3.0。本文其余结构结论仍然有效。
> 审计基准：当前未提交工作树。执行前必须先基线化现有改动，不能把进行中的 registry 重构与目录迁移混为一批。  
> 文档效力：本文取代旧 [development-plan](development-plan.md)；[structural-cleanup-plan](structural-cleanup-plan.md) 作为分析输入保留。

## 1. 最终结论

1. **v3 主包只保留模型兼容与实现选择主链。** 独立 BatchAttention SDK、未接入主链的 kernels、纯研究模型及其专用测试/预热工具，不再与生产目录混放。
2. **“生产未使用”不等于“无价值”。** 活跃研发资产迁入仓库级 `research/`，并作为独立可选分发保留原 `tileinfer.*` 子模块命名空间；现有 `legacy/` 继续冻结、只减不增。这样既不扩大主 wheel，也不破坏 legacy 的既有导入。
3. **不采用 `tileinfer/kernel_api/` 或 `tileinfer/experimental/` 作为最终去向。** 当前 [打包配置](../pyproject.toml) 收进所有 `tileinfer*` 子包，这些改名不能实现生产包分离。
4. **不做为了视觉对称的大搬家。** 不强制 route-O、declarations/implementations、provider/kernels 或 bridge.install 等目录层级。生产仍在使用的 helpers 不是残留，不为清空某个目录而搬动。
5. **先修正确性，再移动文件。** 先统一当前 registry 与测试，再修决策和启动，之后分离研发资产；目录迁移始终保持小步、独立、可回退。

## 2. 分类与处置

| 当前内容 | 证据与判断 | 最终处置 |
|---|---|---|
| contracts、manifests、resolve、registry、bridge、CLI、opaudit | v3 声明、决策、安装和诊断主链；opaudit 被 bridge 实际调用 | 保留在生产包，只修明确问题 |
| 有效 Provider 及 Nemotron candidates | 有声明或安装入口；candidate 不等于正式支持 | 保留；正式选择与 candidate 隔离，不为命名整齐强拆目录 |
| `models/state_layout.py`、`models/lfm3/compat.py` | 分别被 LFM3 runtime 和注册适配调用，且无引擎导入 | 作为生产 helpers 保留；DSV4.1 迁出后 `models/` 仍有合法职责 |
| `models/dsv41/` | 被独立工具和测试使用，未被 v3 bridge 调用 | 迁入 research 分发的 `tileinfer.models.dsv41`；不放入生产 experimental |
| attention、kernels、`metadata.py`、`plan.py` | 构成独立 SDK/内核研发线；与 `contracts/plan.py` 不是同一对象 | 迁入 research 分发并保留原导入路径；配套 examples、tests、benchmarks 同步调整 |
| serving 的 buckets、planner、step、counters | 消费者主要是旧后端和上述 SDK/内核线，不是 v3 bridge | 随对应研发线迁出生产包 |
| serving 的 flags | 仍被 `providers/moe.py` 调用，不能直接删；当前还会经 serving 根包拉入无关模块 | 过渡期将 serving 根包改为 lazy/minimal；最终把正式配置放入 Plan/Provider，把文件 A/B 控件迁入研发工具 |
| serving 的 phases、预烧和 SDK 测试工具 | 服务旧后端或独立内核线，没有 v3 生产调用方 | 仍有研发价值的随对应研发线迁到 `research/`，生产预热未来由已选 Plan 驱动 |
| testing、SDK 取向的 utils | 主要服务测试、benchmark 和研发代码，不应进入生产 wheel | 生产测试 helper 移到 `tests/helpers/`；其余保留原模块名进入 research 分发。无实际消费者的 `sampling_reference.py` 可单独删除 |
| `providers/fused_moe_oot.py` | 模拟 v2 OOT 平台，未接入 registry/bridge，但 legacy shim 仍动态导入它 | 不接入 Nemotron、不扩大 legacy；迁入 research 分发的原模块路径，保持 v2 A/B 可安装 |
| `aot/`、`weights/` 顶层占位包 | 只有“未来使用”说明，没有实现和导入方 | 低优先级删除并同步架构文档；不得误删 DSV4.1 权重模块或 bridge weight map |
| ti_trace 与旧 CUSTOM benchmark | 默认 `--attention-backend CUSTOM`、`TILEINFER_PHASE_*` 与 v3 平台所有权冲突 | 通用 HTTP 压测保留并改为 vendor-first；旧脚本在 v3 替代入口验证后删除主树副本或明确归入研发，不再冒充当前验收入口 |

生产调用链不得依赖 research 分发或 `legacy/`；研发分发可以显式依赖主包，但不能反向成为生产依赖。现有 legacy 不接收新文件，其既有 `tileinfer.*` 导入由可选 research 分发满足。

legacy 并非完全自包含：它仍导入主包 SDK、serving、DSV4.1、kernels 和部分共享 Provider。因此需要同时遵守两条边界：

- **模块可运行**：历史复现环境同时安装匹配版本的主包和 research 分发，不能只安装 v3 主 wheel。
- **数值可复现**：共享的 `providers/moe.py`、Nemotron candidate 等仍是当前代码，latest 主包不等于冻结旧实现；严格 A/B 必须固定 Git 快照和环境锁定文件，不能把“导入成功”写成“旧数值已冻结”。

## 3. 对另一份结构清理方案的评估

| 提议 | 结论 | 理由与修正 |
|---|---|---|
| 根包只保留版本信息 | **采纳导入减重，不采纳直接删导出** | 以模块 `__getattr__` 保留 lazy 兼容 alias；普通 eager alias 仍会加载 SDK。只有另作主版本 API 删除决策时才移除 alias |
| SDK 移到 `tileinfer/kernel_api` | **不采纳** | 仍在生产 wheel；改为独立 research 分发并保留原子模块路径，根包仅在显式访问时 lazy 加载 |
| DSV4.1 移到 `tileinfer/experimental` | **不采纳该位置** | 改为 research 分发中的 `tileinfer.models.dsv41`，保留导入路径并同步独立工具 |
| 全部模型迁入 `bridge/route_o` | **不采纳整体迁移** | Nemotron 没有 `model_impl`，不是 route-O；LFM3 已有轻注册/重实现分离，MuseGlimmer 的问题是导入时机而非目录数量 |
| ATEM parser 独立到 `bridge/parsers` | **采纳，小步单独实施** | parser 不是模型 runtime；保留旧 module re-export，更新 Manifest，并验证旧 Plan 与新 Plan |
| MuseGlimmer 轻注册/重模型拆分 | **采纳，但保持导入路径** | 可用同名 package 的轻量 `__init__` 延迟加载重 runtime，避免改变现有 class locator 和 plan id |
| Provider 拆 declarations/implementations | **不采纳** | registry 已统一来源和 selectable；物理拆分不会增加约束，只会扩大导入与 plan 迁移 |
| flags 移到 `common/flags` | **不是必需的最终修复** | 先让 serving 根包停止 eager import 即可解除无关加载；最终问题是正式配置与研发 A/B 控件的边界，不是目录名 |
| fused_moe_oot 接线或归档 | **均不采用；迁 research 分发** | 强接会复活 v2 平台所有权，直接删除又会破坏 legacy shim；保留原模块路径并移出主 wheel |
| 删除空 aot/weights | **采纳但后置** | 对运行时影响小，在真实资产分离后处理并更新文档 |
| bridge 全量再拆 core/adapters/hooks/runtime | **不采纳** | 会漏改 installer/actor 字符串、静态审计和 shim；现有核心文件保持位置 |
| legacy 放入 `tileinfer/legacy` | **明确禁止** | 会被生产 wheel 收进；legacy 始终保持仓库顶层且不打包 |

当前部分重构已让决策走统一 registry，但仍有测试 monkeypatch 旧的 `TILEINFER_PROVIDERS` 表；已删除的 `resolve/vendor.py` 也仍被开发文档视为兼容导出。先明确这些接口是弃用别名还是主版本删除，并迁移测试到唯一真源，不能只跑新增测试。

## 4. 目标边界

以下是职责边界，不要求为每个名字创建目录，也不要求现有生产 helpers 改名：

```text
TileInfer/
├── tileinfer/                    # 生产 wheel
│   ├── __init__.py               # 轻量元信息 + 不急切加载的可选兼容 alias
│   ├── contracts/
│   ├── manifests/
│   ├── resolve/
│   ├── providers/                # 统一 registry + 现有有效实现
│   ├── models/                   # 生产 state layout、LFM3 compat 等纯 helpers
│   ├── bridge/
│   │   ├── install.py            # 保持现位置
│   │   ├── seams.py              # 保持现位置
│   │   ├── models/
│   │   │   ├── lfm3.py           # 已有轻注册，不为对称搬包
│   │   │   ├── lfm3_model.py
│   │   │   └── muse_glimmer/     # 同名导入路径；轻 __init__ + 重 runtime
│   │   └── parsers/atem.py       # 旧位置保留兼容 re-export
│   ├── cli/
│   └── observ/
├── research/                     # 独立可选分发，不进主 wheel，独立测试
│   ├── pyproject.toml            # 仅打包研发模块，不提供重复的生产根 __init__
│   └── src/tileinfer/            # 保留旧子模块导入路径，供 SDK 与 legacy A/B 使用
│       ├── attention/
│       ├── kernels/
│       ├── models/dsv41/
│       ├── providers/fused_moe_oot.py
│       ├── serving/              # SDK/内核所需 plan、bucket、A/B、观测工具
│       ├── integrations/prewarm.py
│       ├── testing/
│       ├── metadata.py
│       ├── plan.py
│       └── utils.py
├── tests/                        # 生产测试及生产专用 helpers
├── legacy/                       # 维持现状：冻结、只减不增、不进 wheel
└── docs/
```

主分发与 research 分发共享 `tileinfer` 目录，但文件集合必须不相交；research 分发不得覆盖生产根包、models、providers 的 `__init__.py`。需要验证两者共同安装和卸载，避免可选包卸载时删除生产文件。生产根包的 lazy alias 只在用户显式访问旧 SDK 时加载相应模块；未安装 research 时给出明确的可选依赖错误，不影响 v3 serving。

新增 Provider 按能力和语义命名；现有 Provider 的重命名只有在兼容别名、Plan 迁移和实际收益都明确时独立实施，不与本次清理捆绑。Nemotron 的 config/hooks 继续表示厂商模型适配，不能虚构 route-O runtime。

## 5. 必须完成的行为修正

目录清理不能固化现有决策和启动问题：

- **决策**：正式路径只选择 vendor 或已验证 `default`；candidate 不能覆盖可用 vendor。required gap 只产生诊断结果，不产生可安装 Plan；生产路径不提供 `ALLOW_UNSERVABLE` 绕过。
- **配置匹配**：每个 capability 定义封闭、可校验的覆盖键；未知键拒绝。requested、预期解析值和实际解析值分别核对 dtype、quant 和 KV dtype；无法可靠观测时标为 unknown。
- **未纳管启动**：删除默认 Qwen 回退。没有 Plan 且未指定受支持 Manifest 时，bridge 不修改厂商路径；必需适配失败则 fail closed，诊断性失败不得误伤未纳管模型。
- **自动启动**：在 vLLM 构造模型前完成 config/model/parser 注册；在最终 `VllmConfig` 规范化后按启动参数复核决策，并向 EngineCore/Executor/worker 传播完整 Plan，而非只传 plan id。
- **进程边界**：第一阶段覆盖标准 `EngineArgs`/`AsyncEngineArgs`、本地 UniProc/MP。Ray、直接构造 `VllmConfig`、独立 draft 进程在未实现专门传播和测试前，明确拒绝必需适配启动。
- **安装生效**：保持一进程一有效 Plan；registration、construction、graph、worker 各阶段只做职责内安装并复核幂等。worker 创建失败不宣称所有 rank 都未创建。
- **预热与开关**：预热从实际选中的设备 Provider 和 Plan 生成；不把全局内核预烧作为生产必经流程，也不在请求热路径读取 A/B 文件开关。

## 6. 实施顺序

### P0：冻结基线与兼容政策

1. 保存当前工作树基线；按 [status](status.md) 的已知问题逐文件建立非设备测试基线，不能用一次总 pytest 的红/绿掩盖旧失败。
2. 处理 `TILEINFER_PROVIDERS`、`GLOBAL_PROVIDERS`、`resolve/vendor.py` 的唯一真源和兼容语义，删除仍断言旧表能改变决策的测试。
3. 冻结根公共 imports、旧 module imports、旧 Plan 样例、quickstart 和两个 wheel 的文件清单；明确 SDK 兼容及 research 可选分发政策，未来若删除 API 再另设弃用周期。
4. 盘点 legacy 对主包的反向导入，建立“主包 + research”复现环境和 Git 快照标签；legacy 代码不迁移、不改写，冻结政策不变。
5. 先把 AST 引擎导入守卫扩展到 kernels，标记现有 GDN 旧适配的真实消费者，并把守卫中建议迁往 `tileinfer/vllm/` 的错误提示改为 bridge 或 Protocol。

**退出条件**：生产测试基线可信，兼容政策明确，没有决策双真源；已有越层点被记录，不会被“旧守卫全绿”掩盖。

### P1：修决策与启动，不做大规模迁移

完成第 5 节，并将真实模型/架构校验放在任何 config/model/parser 注册副作用之前。根包、models 根包和 serving 根包可先做 lazy/minimal 兼容改造，减少启动和 MoE 首次调用的无关导入，但不删除公共导出、不改 Plan。MuseGlimmer 的轻注册/重 runtime 拆分属于本阶段的启动时序修正，必须以相同导入路径实施并单独验证 plan id 不变。

**退出条件**：行为契约通过；普通 vendor 模型不依赖 TileInfer 也能启动；必需适配不会被静默跳过；旧根导入和 quickstart 仍有效；MuseGlimmer 注册不再急切加载重 runtime。

### P2：分离生产、研发和历史资产

1. 建独立 research 分发，迁移 SDK、kernels、DSV4.1、fused_moe_oot 及其 serving/prewarm/testing 工具；保留原子模块路径，研发测试使用独立入口。
2. 生产仍使用的 models helpers、Provider 和诊断代码留在主包，生产调用链不得依赖 research。旧 SDK 根导出仅作显式访问时的可选兼容入口。
3. 构建并共同安装两个 wheel，运行 legacy 的导入烟测；严格数值 A/B 使用固定 Git 快照，不在 latest 共享 Provider 上伪造冻结结论。
4. 先提供并验证 vendor-first 的 v3 压测入口，再删除或明确归置旧 CUSTOM 脚本；历史 notes 不改写成新结果。
5. 删除确认无消费者的占位内容，修正打包元数据；除已声明的根包可选兼容 alias 外，不新增生产调用链到 research/legacy 的运行时依赖。

**退出条件**：主 wheel 只含生产主链；research wheel 可独立提供旧研发模块且两包文件不冲突；生产 AST 扫描无 research/legacy 和越层引擎导入；legacy 复现环境有明确安装说明。

### P3：只做有明确收益的内部小迁移

1. ATEM 单独迁到 parser 目录，保留旧 re-export，更新 Manifest 和测试，验证旧 Plan 可加载、新 Plan 可生成。
2. 对迁移后的生产包执行扩展后的 AST 守卫，覆盖函数级 vLLM import 和字符串 locator；research 中确属旧后端的适配单独声明，不能冒充 engine-free Provider。
3. 不搬 LFM3、Nemotron、bridge 核心文件，不强制 Provider 物理分层或批量重命名。

**退出条件**：每次迁移独立通过对应模型测试；locator 变化会生成新 plan id，新验证追加证据，历史日志不被改写。

### P4：文档与交付验收

更新 [architecture](architecture.md)、[project-structure](project-structure.md)、[development-rules](development-rules.md)、[performance](performance.md)、[status](status.md) 和 [legacy 说明](../legacy/README.md)，使其描述实际完成后的结构、可选 research 环境和快照复现边界。旧 development-plan 仅保留指向本文的说明。

## 7. 总验收与回滚

### 验收

- **导入**：`import tileinfer.bridge` 不加载 BatchAttention、SDK plan/metadata 或研究模型；lazy alias 在显式访问前不加载旧 SDK。
- **兼容**：P1 的旧根导入和 quickstart 不依赖 research；拆包后，安装 research 分发的环境中旧根导入、`tileinfer.plan/metadata/attention`、quickstart、ATEM 旧 locator 和 legacy 导入烟测有效；MuseGlimmer 拆分不改变 plan id。
- **构建**：主 wheel 不含研发 kernels/SDK、测试工具或空占位包，唯一插件入口不变；research wheel 不含生产根包文件。共同安装、分别导入和卸载 research 均不破坏主包。
- **依赖**：生产包无 research/legacy 导入；只有 bridge 可导入 vLLM/vllm-ascend；AST 守卫同时检查函数级 import 和字符串 locator。
- **决策与启动**：candidate 不改变正式选择；required gap 无可安装 Plan；无默认 Qwen；本地 UniProc/MP 验证完整 Plan 和 rank 一致性，未支持入口明确报错。
- **测试范围**：按 status 的已知顺序污染逐文件核对；覆盖根公共 API、quickstart、flags/MoE、ATEM/Muse、旧/新 Plan、Nemotron 和新增 kernels AST 守卫，不能只跑 layer_deps 或新增 registry 测试。
- **设备回归**：受影响模型按 [验证矩阵](verification-matrix.md) 重跑适用 C1–C4；目录移动本身不得写成性能提升。
- **工具与文档**：当前 v3 脚本/runbook 不再默认 CUSTOM 或 v2 相位变量；README 命令与运行手册一致，本地文档链接有效。

### 回滚

每个阶段、每个 locator 迁移独立提交。迁移失败时恢复文件位置或兼容 alias，并重新验证 Plan；不得通过恢复默认 Qwen、candidate 覆盖或 unservable 强制安装来“回滚成功”。研发资产迁移失败可恢复源码位置，但不能让生产包重新依赖 research/legacy。
