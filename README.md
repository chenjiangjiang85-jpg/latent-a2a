# latent-a2a — 视频同款：A2A 走 hidden state，不走文字

Agent 之间发任务不再只靠文本。sender 把自己生成消息时的 **last-layer hidden
states**（fp16 张量）作为 `latent` 消息部件发给 receiver，receiver 端用一个
**冻结双模型 + 拟合好的 bridge**（均值中心化 ridge / Procrustes + norm 校准）
把 sender 的表征空间翻译成自己的 input-embedding 空间，作为 **continuous
prefix** 注入，直接继续生成。text 通道保留为回退/可审计通道。

```
┌──────────┐  tasks/send {text draft, latent[K,896] fp16}   ┌────────────┐
│ sender   │ ──────────────────────────────────────────────▶│ receiver   │
│ Qwen2.5  │   (JSON-RPC over HTTP, sha256 + base64)        │ SmolLM2    │
│ 0.5B     │                                                │ bridge:    │
│ frozen   │◀── text (reply / fallback) ────────────────────│ ridge 896→ │
└──────────┘                                                │ 960, frozen│
      │  register / discover                                 └────────────┘
      ▼                                                             ▲
┌──────────────────────────────────────────────────────────────────────┐
│ directory  http://<HOST>:18100/agents   (a2a-1.0 discovery, IP:port) │
└──────────────────────────────────────────────────────────────────────┘
```

## 目录

```
latent_a2a/
  wire.py        latent 部件序列化（fp16 + base64 + sha256）
  bridge.py      跨模型表征翻译器：fit_orthogonal / fit_ridge / align_pairs / Bridge
  agent.py       LatentAgent：draft() 抠 hidden、respond() 注入 prefix 生成
  transport.py   HTTP 端点：/.well-known/agent-card.json + POST /tasks (JSON-RPC 2.0)
  directory.py   发现服务：POST /register、GET /agents
  client.py      最小 RPC 客户端（老板端也用它）
scripts/
  fit_bridge.py  离线校准 bridge（字符 offset 跨 tokenizer 对齐）
  serve_all.py   一键起全套（0.0.0.0，老板远程连接入口）
  a2a_cli.py     老板端 CLI：list / card / ask --channel latent|text
  run_demo.py    单题端到端演示（text vs latent 双通道对比）
  run_eval.py    三臂评测：alone / text / latent（准确率 + 延迟 + 线上字节）
data/
  calibration.txt  bridge 校准语料（900 句）
  qa.json          评测集（28 题短答案事实问答）
bridges/           拟合产物 .npz + .meta.json
models/            本地权重（Qwen2.5-0.5B-Instruct、SmolLM2-360M-Instruct）
```

## 快速开始

```bash
# 1) 拟合 bridge（双模型冻结，只需一次）
python3 scripts/fit_bridge.py \
  --sender models/Qwen2.5-0.5B-Instruct \
  --receiver models/SmolLM2-360M-Instruct \
  --out bridges/qwen05b_smolm2.npz --method ridge

# 2) 单题演示
python3 scripts/run_demo.py

# 3) 三臂评测
python3 scripts/run_eval.py

# 4) 起全套服务（供远程连接）
python3 scripts/serve_all.py            # 0.0.0.0:18100/18101/18102
```

## 老板怎么连（远程端）

服务起来后打印本机 IP。老板侧（同网/VPN/隧道可达的 `IP:PORT`）：

```bash
# 看有哪些 agent
python3 scripts/a2a_cli.py --directory http://<IP>:18100 list

# 用 latent 通道提问（默认）
python3 scripts/a2a_cli.py --directory http://<IP>:18100 ask "你的问题"

# 对照文本通道
python3 scripts/a2a_cli.py --directory http://<IP>:18100 ask "你的问题" --channel text
```

任何能发 HTTP 的客户端同样可接：`GET /.well-known/agent-card.json` 发现
能力（`latentChannel: {hiddenDim, payload, bridgeId, fallback}`），`POST /tasks`
发 JSON-RPC 任务。**只开 IP+端口直连，不做任何域名操作。**

## 协议要点（相对 a2a/1.0 的扩展）

- 消息 `parts` 支持两类部件：
  - `{"type":"text","text":...}`
  - `{"type":"latent","bridgeId","shape":[K,d],"dtype":"float16","data":<b64>,"sha256"}`
- receiver 按 `bridgeId` 载入对应 bridge；未知 bridgeId → 回退 text 通道。
- fp16 是下限：已知证据表明 latent payload int8 量化会端到端崩掉，
  压缩通道必须重新端到端验证。
- 评测只看 receiver 的任务输出；bridge held-out cosine 只是几何诊断。

## 当前实测（本机 MPS，28 题，greedy）

### 六臂对比（`data/eval_results_dist.json`）

| 臂 | 准确率 | s/case | wire B/case | 说明 |
|---|---|---|---|---|
| receiver alone（裸 SmolLM2-360M） | 3.6% | 0.16 | - | 基线 |
| **text handoff**（修复 prompt 后） | **85.7%** | 0.25 | 258 B | 标准 A2A |
| **latent handoff**（hidden + bridge） | 28.6% | 0.62 | 95,834 B | 真协作增益，8× 基线 |
| dist handoff @ w=1.0（采样前 top-k） | 89.3% | 0.69 | 13,983 B | ≈ sender 独唱（见下） |
| dist @ w=0.7 / 0.5 / 0.15 | 67.9% / 21.4% / 3.6% | - | 13,983 B | 低权重崩溃 |
| sender 独唱（Qwen 自己答） | 96.4% | - | - | dist 的上界 |

### 修复记录（本轮发现并修掉的真实缺陷）

1. **text 通道 prompt 结构 bug**：原来是 `draft + "\n\nQuestion: ...\nAnswer:"`，
   而 draft 本身已含答案，receiver 立刻吐 EOS → **空回复**。改成
   `Question → draft → "Answer the question concisely.\nAnswer:"` 后
   **25.0% → 85.7%**。
2. **并发不安全**：`ThreadingHTTPServer` 每请求一线程，HF forward 会互相污染
   KV cache，导致随机空回复。加 `INFER_LOCK` 后 4 路并发全部非空
   （`latent_a2a/transport.py`）。
3. **dist 低权重崩溃**：对数域混合下 receiver 自身先验占优时淹没答案。

### 诚实结论（重要，别外引错）

1. **text 通道是最强的协作通道**（85.7%）。修好 prompt bug 后它远超 latent。
2. **dist@1.0 的 89.3% 不是协作增益**：sender 单独回答就有 96.4%，w=1.0 时混合分布
   退化为纯 sender 分布，receiver 只做 surface-form token 转码。这是
   "高质量零文字转码"，不是"两个模型协作变强"。
3. **latent 通道目前落后 text**：28.6% vs 85.7%。小 receiver 只能从 last-layer
   连续向量里捞到有限信号。这是**本机 360M/0.5B 小模型对的真实结论**，不是
   视频口径——视频用的是大模型对，且不承诺 latent 在所有任务上赢 text。
4. **dist 的独立价值**：采样前分布过线，wire 上 14KB（vs latent 96KB）且不含任何
   文字，可作为第二个独立非文本信道。

### 诊断（决定优化方向的关键实验）

- **正则无关**：λ 从 1e-8 到 1 全部 0.5519，不是正则问题。
- **对齐真实存在**（非噪声）：正配对 0.56 vs 打乱对照 0.049。
- **层扫描 —— 几何与任务反向，这是最有价值的发现**：

  | sender 层 | bridge held-out cos | 端到端 latent 准确率（28 题） |
  |---|---|---|
  | 0（embedding 层） | **0.8416** | **10.7%** |
  | 8 | 0.6511 | - |
  | 16 | 0.6240 | - |
  | 24（last） | 0.5519 | **28.6%** |

  **浅层几何可译性高得多（0.84 vs 0.55），任务分数却低得多（10.7% vs 28.6%）。**
  两个 bridge 产物都保留：`bridges/qwen05b_smolm2_L0.npz`（高几何）与
  `bridges/qwen05b_smolm2.npz`（默认，任务更好）。

  解释：L0 hidden 就是 token embedding，翻译过去等于"把 sender 词表的 token
  内容塞给 receiver"，跨词表语义接不住；而 last 层携带的是**生成时的推理状态**
  （"我现在倾向于说什么、已经排除了什么"），那才是对小模型有用的。

  **方法论教训（已写进代码注释）**：优化 latent 通信时，**不要用 held-out cosine
  选 bridge**——它会把你引向错误的层。这正是 literature 所说的
  "autoencoder metric trap"，本机复现了：几何 0.84 的 bridge 任务分数更低。
  唯一可信的指标是 receiver 的下游任务输出。

- **下一步该往哪走**：要让 latent 通道真正超过 text，需要注入到 **receiver 中层**
  而非 embedding prefix（Cache-to-Cache / LatentMAS 的中层共识），或用
  cross-attention bridge（XBridge 式 264M 参数）替代线性映射。
  `latent_a2a/midlayer.py` 已实现带零初始化门控的 cross-attention 适配器
  （14.3M 参数 = receiver 的 3.96%），hook 已验证可插入且零门控时输出逐 token 不变。

### bridge 几何指标

held-out cosine ≈ 0.55（21.8k 对齐样本，896→960 线性 ridge）——跨模型线性互译的
真实天花板，不是任务指标。

### 调参 A/B（8 题小样本）

- prefix 位置：问题后 4/8 > 问题前 3/8 → 默认 `latent_position="after"`
- latent 臂加 `"\nAnswer:"` cue：1/8——cue 把 receiver 锚回原生分布、洗掉 prefix，**不要加**（agent.py 有注释）
- 矩形 Procrustes（d_s>d_r 丢低谱）0.98 vs ridge 1.00（合成）→ 默认 ridge

## 已知限制（诚实清单）

1. **线性 bridge 只搬"想说什么"，不搬"怎么想的"**——跨模型可译性集中在输出
   空间几何（Ventriloquist 的结论），中层融合是另一个量级的工程。
2. 矩形 Procrustes 在 d_s>d_r 时丢低谱方向，跨维度场景默认用 ridge。
3. latent 线上体积远大于短文本（fp16 密集张量 vs 17bit/token），省的是
   receiver 侧重复理解与信息保真，不是带宽。
4. 商用闭源 API 拿不到 hidden state——本方案只对开源权重/自托管模型开放。
5. latent 通道不可被人直接审计——text fallback 必须保留作为可审计通道。
6. 端到端目前是单进程 HTTP localhost；跨机走 IP:PORT 直连，可叠 frp/VPN。

## 依赖

- Python 3.14、torch 2.12（MPS）、transformers 5.9、tokenizers 0.22、numpy
- `kernels` 需 `>=0.12,<0.13`（transformers 5.9 的硬约束）
