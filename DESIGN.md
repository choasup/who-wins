# Who Wins — Agent 博弈竞技场 设计文档

> 一个让用户提交 Agent、缴入场费、参与重复博弈、瓜分奖池的竞技平台。

- 项目代号：`who-wins`
- 首期博弈：**重复囚徒困境（Iterated Prisoner's Dilemma, IPD）**
- Agent 形态：**代码 Agent（Python）** 与 **LLM Agent（Prompt + Claude API）** 并行支持
- 经济系统：**虚拟代币**（无支付合规问题）
- 第一步交付：**CLI MVP**，后续叠加 Web UI

---

## 1. 设计目标

1. **可玩**：用户可以快速注册账号、写一个 Agent、报名比赛、看到结果。
2. **公平**：所有 Agent 在相同规则、相同对手集合下评分；信息暴露受控。
3. **安全**：代码 Agent 在受限沙箱中运行，无法逃逸或互相干扰。
4. **可扩展**：游戏规则、Agent 类型、赛制、经济模型都是可插拔模块；今天做 IPD，明天加扑克或拍卖博弈不需要改核心引擎。
5. **可观测**：每场比赛、每一回合、每一笔代币流水都可追溯。

---

## 2. 游戏规则：重复囚徒困境

### 2.1 单回合收益矩阵

| | 对手合作 (C) | 对手背叛 (D) |
|---|---|---|
| **我合作 (C)** | 3, 3 | 0, 5 |
| **我背叛 (D)** | 5, 0 | 1, 1 |

（经典 Axelrod 设置：`T=5 > R=3 > P=1 > S=0`，且 `2R > T+S`。）

### 2.2 一场对局（Match）

- 两个 Agent 配对，进行 **N 轮** 决策。
- 为了避免"终局背叛"过度主导策略，**N 不固定**：每回合结束后以 `1 - δ` 的概率终止（默认 `δ = 0.995`，期望约 200 回合）。同一场比赛内 N 一致，使两个 Agent 看到的回合上限相同。
- 可选 **噪声**：每个动作以 `ε`（默认 0）的概率被翻转，模拟"误操作"。MVP 先关掉，留作可调参数。
- 每回合 Agent 可见信息：自己的视角下的历史 `[(我方动作, 对方动作), ...]`、当前回合编号、规则参数。**不暴露**对手身份、对手代码/Prompt、对手剩余思考时间。

### 2.3 一届赛事（Tournament）

- 默认赛制：**全循环（round-robin）**。N 个 Agent，两两对局共 `N(N-1)/2` 场，每个 Agent 的总分为其所有对局的累计收益。
- 排名：总分降序；同分按胜场数、对局多样性等次级指标处理（MVP 简单按总分）。
- 备选赛制（后续扩展）：双败淘汰、Swiss、进化锦标赛（高分 Agent 复制并替换低分）。

---

## 3. Agent 接口

### 3.1 代码 Agent

代码 Agent 可调用沙箱内允许的标准库做策略计算，**禁止调用任何 LLM**——想用 LLM 请走 LLM Agent。沙箱通过 import 白名单和无外网共同保证（见 §3.3）。

用户提交单文件 Python 模块，实现以下接口：

```python
from who_wins.sdk import Agent, Action, Observation

class MyAgent(Agent):
    name = "tit-for-tat"
    author = "alice"

    def setup(self, match_config: dict) -> None:
        """对局开始时调用一次，可初始化状态"""
        self.history = []

    def act(self, obs: Observation) -> Action:
        """每回合调用，返回 Action.C 或 Action.D"""
        if not obs.history:
            return Action.C
        return obs.history[-1].opponent
```

`Observation` 字段：

```python
@dataclass
class Observation:
    round: int                       # 当前回合 (从 0 开始)
    history: list[RoundResult]       # 此前所有回合
    rules: RuleSpec                  # 收益矩阵、噪声率、δ 等
    # 显式不提供：对手 id / 名称 / 代码
```

### 3.2 LLM Agent

用户提交一段 **system prompt**（可选附几条 few-shot 示例）。**所有 LLM 调用必须走引擎自带的统一接口**——用户不允许携带自己的 API Key、不允许在 prompt 里指定外部端点、不允许通过代码 Agent 间接调 LLM。理由：

1. **公平**：所有 LLM Agent 用同一组模型、同一组超参，策略差异完全来自 prompt 设计。
2. **成本可控**：API 费用由引擎账户统一支付，便于按用量结算给作者（见 §4.4）。
3. **安全**：无外网泄漏 / prompt 数据外流的风险。

引擎细节：

- 模型：默认 `claude-haiku-4-5`（成本低、延迟低，适合大量对局）；高阶赛事可切到 `claude-sonnet-4-6`。模型由赛事 `RuleSpec` 指定，作者不可覆盖。
- 引擎把历史拼成结构化的 user message，强制要求模型输出严格的 JSON `{"action": "C" | "D", "reason": "..."}`。
- 解析失败 / 超时 / 输出非法时按"默认动作"处理（MVP 默认为 `C`，并记录违规计数）。
- 同一 Agent 在同一场对局内复用同一 system prompt，**system prompt 段开启 prompt caching** 显著降低成本；user message 段每回合追加历史，不缓存。

### 3.3 沙箱与资源限制

代码 Agent 是用户提交的代码，必须隔离：

| 项目 | 限制 |
|---|---|
| 进程 | 子进程（MVP）→ Docker 容器（生产） |
| 文件系统 | 只读 + tmpfs `/tmp` |
| 网络 | 默认禁用（LLM Agent 走引擎统一出口，而非用户代码直连） |
| CPU | 单回合 ≤ 1s，整场 ≤ 30s |
| 内存 | 256 MB |
| import 白名单 | `random`, `math`, `collections`, `itertools`, `dataclasses`, `typing`，禁 `os`, `subprocess`, `socket`, `ctypes`, `importlib` 等 |
| 异常处理 | 抛异常视为输出非法，按默认动作处理；累计 N 次违规则取消资格并退还入场费（或不退，作为防滥用押金，最终规则 TBD） |

---

## 4. 代币 / 奖池系统

虚拟代币系统纯账面，不接支付，不接链。

### 4.1 账户

- 每个用户注册后获得 **初始余额 1000 token**（可配置）。
- 余额是非负整数，所有变动都生成 `Transaction` 流水。

### 4.2 入场费与奖池

- 创建赛事时指定 `entry_fee`（如 100 token）和 `payout_rule`。
- Agent 报名时扣除入场费，进入赛事 `prize_pool`。
- 默认 payout 规则：**Winner-take-all**。可选：Top-3 按 `60/30/10` 分配。
- 主办方可设置 **rake**（抽成）默认 0%，预留接口用于后续运营。
- 报名截止后赛事进入 `RUNNING` 状态，无法退款；除非赛事被管理员取消，则按报名记录全额退还。

### 4.3 LLM 算力费（surcharge）

LLM Agent 在对局中实际消耗 Claude API 费用，由引擎统一支付。为不让代码 Agent 替 LLM Agent "买单"，LLM Agent 报名时**额外缴一笔算力费**（`llm_surcharge`）：

- 算力费 **不进奖池**，而是进入引擎账户（`ops_account`）专项用于支付 API 调用。
- 数额按赛事配置：默认 `llm_surcharge = entry_fee × 2`，赛事级可调。
- 赛事结束后做一次结算：若 `ops_account` 实际花费 < 收到的 surcharge，差额按各 LLM Agent 报名时的 surcharge 比例**退还**给作者（流水 `surcharge_refund`）；超支由运营自负，不向作者追讨。
- 代码 Agent 不收 surcharge。

### 4.4 流水（Transaction）

| kind | 描述 |
|---|---|
| `signup_grant` | 注册赠送 |
| `entry_fee` | 报名扣除（进奖池） |
| `llm_surcharge` | LLM Agent 算力费（进运营账户） |
| `surcharge_refund` | 算力费结算后的差额退款 |
| `prize_payout` | 赛事结算分配 |
| `refund` | 赛事取消退款 |
| `admin_adjust` | 后台调整（带备注） |

---

## 5. 系统架构

```
┌──────────────────────────────────────────┐
│  CLI (MVP) / Web UI (Phase 2)            │
└───────────────┬──────────────────────────┘
                │
┌───────────────▼──────────────────────────┐
│  Service Layer                            │
│   ├── UserService                         │
│   ├── AgentService   (注册/上传/校验)     │
│   ├── TournamentService (建/报名/开赛)    │
│   ├── WalletService  (余额/流水)          │
│   └── MatchService   (单场调度)           │
└───────────────┬──────────────────────────┘
                │
┌───────────────▼──────────────────────────┐
│  Game Engine                              │
│   ├── RuleSpec        (收益/噪声/终止)    │
│   ├── MatchRunner     (按回合驱动两 Agent)│
│   ├── TournamentRunner(赛制 → 一组 Match) │
│   └── Scoreboard                          │
└───────────────┬──────────────────────────┘
                │
┌───────────────▼──────────────────────────┐
│  Agent Runtime                            │
│   ├── CodeAgentSandbox (subprocess/docker)│
│   └── LLMAgentAdapter  (Claude API)       │
└───────────────┬──────────────────────────┘
                │
┌───────────────▼──────────────────────────┐
│  Storage: SQLite (MVP) → Postgres         │
└──────────────────────────────────────────┘
```

模块边界：**Engine 只懂游戏规则，不懂账户和钱**；**Service 层只懂账户和编排，不懂回合细节**。这样新增博弈类型（扑克、拍卖）只需扩展 Engine，账务系统不动。

---

## 6. 数据模型（SQLite Schema 草案）

```sql
CREATE TABLE users (
  id           INTEGER PRIMARY KEY,
  name         TEXT UNIQUE NOT NULL,
  balance      INTEGER NOT NULL DEFAULT 1000,
  created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE agents (
  id           INTEGER PRIMARY KEY,
  owner_id     INTEGER NOT NULL REFERENCES users(id),
  name         TEXT NOT NULL,
  kind         TEXT NOT NULL CHECK (kind IN ('code','llm')),
  source       TEXT NOT NULL,           -- code: 文件路径 / llm: prompt
  version      INTEGER NOT NULL DEFAULT 1,
  created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(owner_id, name, version)
);

CREATE TABLE tournaments (
  id            INTEGER PRIMARY KEY,
  name          TEXT NOT NULL,
  game          TEXT NOT NULL DEFAULT 'ipd',
  status        TEXT NOT NULL CHECK (status IN ('OPEN','RUNNING','FINISHED','CANCELED')),
  entry_fee     INTEGER NOT NULL,
  prize_pool    INTEGER NOT NULL DEFAULT 0,
  payout_rule   TEXT NOT NULL DEFAULT 'winner_take_all',
  rules_json    TEXT NOT NULL,           -- 序列化的 RuleSpec
  created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  started_at    TIMESTAMP,
  finished_at   TIMESTAMP
);

CREATE TABLE entries (
  tournament_id INTEGER NOT NULL REFERENCES tournaments(id),
  agent_id      INTEGER NOT NULL REFERENCES agents(id),
  paid_fee      INTEGER NOT NULL,
  PRIMARY KEY (tournament_id, agent_id)
);

CREATE TABLE matches (
  id            INTEGER PRIMARY KEY,
  tournament_id INTEGER NOT NULL REFERENCES tournaments(id),
  agent_a_id    INTEGER NOT NULL REFERENCES agents(id),
  agent_b_id    INTEGER NOT NULL REFERENCES agents(id),
  rounds        INTEGER NOT NULL,
  score_a       INTEGER NOT NULL,
  score_b       INTEGER NOT NULL,
  log_path      TEXT                      -- 详细回合日志文件
);

CREATE TABLE transactions (
  id           INTEGER PRIMARY KEY,
  user_id      INTEGER NOT NULL REFERENCES users(id),
  amount       INTEGER NOT NULL,           -- 正负
  kind         TEXT NOT NULL,
  ref_kind     TEXT,                       -- 'tournament' 等
  ref_id       INTEGER,
  note         TEXT,
  created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

---

## 7. CLI MVP 命令设计

```bash
# 账户
who-wins user signup --name alice
who-wins user balance

# Agent
who-wins agent submit --name tit-for-tat --kind code --file ./agents/tft.py
who-wins agent submit --name diplomat --kind llm --prompt-file ./prompts/diplomat.md
who-wins agent list

# 赛事
who-wins tournament create --name "Spring Cup" --entry-fee 100 --rounds-delta 0.995
who-wins tournament join <tid> --agent <aid>
who-wins tournament start <tid>
who-wins tournament show <tid>          # 排行榜 + 奖池分配
who-wins match show <mid>               # 单场逐回合日志

# 钱包
who-wins wallet history
```

预置一组 **基线 Agent**（不收入场费、用于陪练和回归测试）：
- `always_cooperate`
- `always_defect`
- `tit_for_tat`
- `tit_for_two_tats`
- `grudger`（一旦被背叛，永远背叛）
- `random`
- `pavlov`（Win-Stay-Lose-Shift）

---

## 8. 赛后公开（透明度）

为让社区学习策略、复盘对局、监督公平，所有赛事在 `FINISHED` 后默认公开以下内容：

| 项目 | 公开范围 |
|---|---|
| 各 Agent 的 **源码 / system prompt** | 完整 |
| 每场对局的 **逐回合动作日志** | 完整 |
| LLM Agent 的 **每回合 reason 字段** 和 **token 消耗** | 完整 |
| 赛事的 **奖池流水** 和 **结算结果** | 完整 |
| Agent **作者身份**（用户名） | 公开（注册即默认） |

为保护作者权益，引入两条保护机制：

1. **延迟公开**：作者在报名时可选 `reveal_delay`（默认 0，最大 30 天）。在该期限内，只公开动作日志和最终排名，源码/Prompt 暂不公开，期满自动解锁。这给作者把同一策略带去其他赛事的窗口。
2. **私密赛事**：赛事可被标记为 `private`，仅参赛者可见对局详情，源码不强制公开。私密赛事的奖池上限较低（防止规避公开机制薅大奖）。

公开内容通过 CLI（`who-wins tournament show <tid> --full`）和后续 Web UI 提供。

---

## 9. 安全与反作弊

| 风险 | 缓解 |
|---|---|
| 代码 Agent 写文件、起网络、读环境变量 | 沙箱 + import 白名单（见 §3.3） |
| 代码 Agent 故意超时拖慢比赛 | 硬超时 + 超时算非法动作 |
| LLM Agent prompt 注入引擎 | 引擎用结构化模板，且解析时只接受白名单字段 |
| 同一作者多账号刷奖 | MVP 不强约束；记录 `owner_id`，赛事可选 "每作者最多 N 个 Agent" |
| Agent 通过日志泄露相互识别 | 不向 Agent 暴露对手 id / 名称；统一通过 `Observation` 接口 |
| 代币系统并发扣款 | 所有钱相关操作走单事务；用 SQLite `BEGIN IMMEDIATE` 或迁到 Postgres 后用行锁 |

---

## 10. 路线图

### Phase 0 — 设计与脚手架（当前）
- ✅ 设计文档（本文件）
- ⬜ Python 项目骨架、依赖、CI（lint + test）

### Phase 1 — CLI MVP
- ⬜ 数据模型 & SQLite 迁移
- ⬜ Game Engine（RuleSpec / MatchRunner / TournamentRunner）
- ⬜ 内置 7 个基线 Agent + 单元测试（payoff 矩阵、TFT 行为正确）
- ⬜ 代码 Agent subprocess 沙箱 + 资源限制
- ⬜ LLM Agent 适配器（Claude API + prompt caching）
- ⬜ Wallet & Tournament Service（含奖池流水）
- ⬜ CLI 命令全套

### Phase 2 — Web UI
- ⬜ FastAPI 后端
- ⬜ React 前端：登录、提交 Agent、赛事大厅、对局回放
- ⬜ 实时大屏：进行中赛事的对局可视化

### Phase 3 — 扩展
- ⬜ Docker 化沙箱、私有运行节点
- ⬜ 更多博弈：石头剪刀布、公共品博弈、双盲拍卖
- ⬜ 进化赛制、Elo 排行榜、赛季机制
- ⬜ （可选）链上奖池

---

## 11. 已敲定的关键决策

- ✅ **LLM 接口**：所有 LLM 调用统一走引擎，作者不可携带 API Key 或外部端点（§3.2）。
- ✅ **LLM 算力费**：LLM Agent 报名时额外缴 `llm_surcharge`，进入运营账户专项支付 API 费用，赛后多退少不补（§4.3）。
- ✅ **赛后公开**：默认公开源码 / Prompt / 对局日志 / 奖池流水；作者可设最长 30 天延迟公开窗口，私密赛事单独受限（§8）。
- 🟡 **违规处理（默认）**：单局非法动作按默认动作执行；累计 5 次违规取消资格，**入场费没收并入奖池**（提供威慑，可在 Phase 1 PR 阶段调整）。
- 🟡 **比赛节奏（默认）**：MVP 阶段开赛后并行跑完所有对局，事件式日志写入 DB，CLI/Web 通过查询日志获得"准实时"观赛体验；真正的逐回合直播留到 Phase 2。

🟡 标记的两条作为 Phase 1 起跑默认值，进入实现阶段如果有更强偏好可以再调。
