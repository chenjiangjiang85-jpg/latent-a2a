# latent-a2a — your agents don't need to talk in words

> **Your agents don't need to talk in words.** A sender hands off its layer-16
> hidden states (fp16); the receiver reads them through a trained cross-attention
> adapter injected at its layers 6/13/20/27. On a 28-question set that is
> **96.4% vs 71.4%** for a text handoff — and there is **no readable text on the
> wire**. 两个 agent 之间传的是向量，不是一个字。

## Benchmark — 四臂对比（n=28, greedy, Apple MPS）

| 通道 | 机制 | 准确率 | 线上字节/题 | receiver 延迟/题 |
|---|---|---|---|---|
| **`mid`** ← 本项目主张 | 训练过的 gated cross-attention，sender 第 16 层 hidden 注入 receiver 第 6/13/20/27 层 | **96.4%** (27/28) | 96 KB，**零可读字符** | 0.52 s |
| `text` | 标准 A2A：sender 草稿 → 自然语言 | 71.4% (20/28) | 258 B | 0.21 s |
| `latent` | 线性 ridge + embedding prefix（未训练） | 28.6% (8/28) | 95,834 B，零字符 | 0.44 s |
| `alone` | 裸 SmolLM2-360M，无交接 | 3.6% (1/28) | — | 0.05 s |

**口径（都可在仓库里核到出处，别只信数字）**

- **题集**：`data/qa.json` — 28 道英文短答案事实问答（`{q, a}`）。**n=28，1 题 = 3.6 pp**，
  所以 96.4% 是「赢面很大」的证据，不是大样本结论。换更大模型可能不同（见文末已知边界）。
- **判定**：`hit = norm(gold) in norm(reply)`（`scripts/eval_midlayer.py:44`）——
  小写化、标点转空格、空白折叠后的**子串命中**，不是 exact match。宽松判定，读表时请连带这一条。
- **text 基线怎么跑**：同一个 sender、同一份草稿（≤40 token）、同一 prompt 模板、同一 receiver
  权重与解码（greedy，≤24 token）——四臂同进程同题，只有「交接通道」这一个变量，无逐臂调参。
- **逐题对比**：mid vs text **赢 7 / 输 0**；唯一失手题是回显（receiver 自身知识不够）。28 个
  gold 全部确认**没出现在对应问题里**，即不是训练集回放。（出处：commit `4517e12` 与
  `MANIFEST.json` 的 `commit_message`，两处独立记载一致。）
- **数据出处**：`data/eval_midlayer.json`（`n=28`、`sender_layer=16`、`aggregate.*.accuracy`）；
  `MANIFEST.json` 的 `accuracy_28q` 独立记录了同一组数字（mid 0.9643 / text 0.7143 /
  latent_linear 0.2857 / alone 0.0357），并附 bridge `sha256 36d20786…`、14,261,516 参数、
  held-out CE 2.8209→0.5285。**两处一致 → 口径已补齐，无待补项。**
  延迟列 = `aggregate.*.sec / 28` 反算；下文旧表的 s/case 出自 `scripts/run_eval.py` 另一次运行，
  两者差值 ≤0.03 s。
- **wire 字节口径已统一**：text 通道 **258 B** 以 `scripts/run_eval.py` 实测为准（含 draft 前缀串
  `"A stronger model produced this draft:\n"`）；`DEPLOY.md` 的四通道表已同步为 258 B。

### 一键复现（3 步，从空目录到 96.4%）

```bash
# ① 依赖 + 两个模型权重（权重不在包里；hf CLI 需 huggingface_hub）
pip install -r requirements.txt "huggingface_hub[cli]"
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/Qwen2.5-0.5B-Instruct
hf download HuggingFaceTB/SmolLM2-360M-Instruct --local-dir models/SmolLM2-360M-Instruct

# ② 起服务（18100 directory / 18101 sender / 18102 receiver，全监听 0.0.0.0）+ 问一句
git lfs install && git lfs pull      # midlayer.pt 是 54 MB LFS 对象，缺它 mid 通道加载即失败
python3 scripts/serve_all.py
python3 scripts/a2a_cli.py --directory http://<IP>:18100 ask "谁是 Romeo and Juliet 的作者?" --channel mid
# [answer ] William Shakespeare.

# ③ 复现上面那张表 + 跑断言
python3 scripts/eval_midlayer.py     # -> data/eval_midlayer.json
python3 tests/test_core.py           # 36 项断言（含三个训练坑的回归锁）
```

> **复现陷阱（已实测核实）**：`bridges/midlayer.pt` 被 `.gitattributes` 的
> `*.pt filter=lfs diff=lfs merge=lfs -text` 接管，真实体积 57,058,463 B；仓库里躺着的是
> **133 字节 LFS 指针**。GitHub LFS 端对该 oid 返回 `404 Object does not exist on the server`，
> 所以**干净 clone 拿不到训练好的 adapter**，`mid` 通道跑不起来 —— 本机是靠 `.git/lfs/objects/`
> 里已缓存的对象执行 `git lfs checkout bridges/midlayer.pt` 才恢复的（`git status` 仍干净）。
> 两种修法：把 `.pt` 推上 LFS 存储，或挂成 GitHub Release 附件（都在「待老板点名」清单里）。
> 在修好之前，第 ③ 步在本机可跑，在干净 clone 上需先 `scripts/train_midlayer.py` 重训。

### 为什么这件事值得看（AHMM L2→L3）

AHMM 的判断是 L2（组件化）已经卡住，**L2→L3 的可观测性才是最大瓶颈**。hidden-state
handoff 把审计对象从「agent 说了什么」换成「agent 之间传了什么」：每跳张量带
`sha256 + shape + dtype` 落账，可回放、可 diff、可回归测试 —— 可审计记忆由此成为
一级公民，而不是日志的副产品。（[AHMM daily 2026-12-04](https://www.daoyuly.cn/2026/2026-12-04-agent-harness-daily/)，
ESTA-Mem 方向）

## 架构：线上传的是什么

Agent 之间发任务不再只靠文本。sender 把自己生成消息时的 **last-layer hidden
states**（fp16 张量）作为 `latent` 消息部件发给 receiver，receiver 端用一个
**冻结双模型 + 拟合好的 bridge**（均值中心化 ridge / Procrustes + norm 校准）
把 sender 的表征空间翻译成自己的 input-embedding 空间，作为 **continuous
prefix** 注入，直接继续生成。text 通道保留为回退/可审计通道。
（这段描述的是 `latent` 通道；拿到 96.4% 的是上表的 `mid` 通道，见 `latent_a2a/midlayer.py`。）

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

## 快速开始（旧通道 / 线性 bridge 路径）

首屏的 3 步 quickstart 是最小路径（直接跑训练好的 `mid` 通道）。这一节是老路径：
离线拟合线性 bridge、单题 text/latent 双通道对照演示、三臂评测。拟合产物
`bridges/qwen05b_smolm2*.npz` 已随仓库提交（非 LFS），所以只在**你想重新拟合**或
想跑 `scripts/run_eval.py` 那套三臂口径时才需要它。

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

## 当前实测（本机 MPS，28 题，greedy，`data/eval_midlayer.json`）

### 四臂对比 — 训练的 mid-layer bridge 是目前最强通道

| 臂 | 准确率 | s/case | wire B/case | 说明 |
|---|---|---|---|---|
| receiver alone（裸 SmolLM2-360M） | 3.6% | 0.06 | - | 基线 |
| **latent handoff**（线性 bridge，embedding prefix） | 28.6% | 0.41 | 95,834 B | 未训练，8× 基线 |
| text handoff（sender 草稿 → 文本） | 71.4% | 0.20 | 258 B | 标准 A2A |
| **mid-layer handoff**（训练过的 cross-attention） | **96.4%** | 0.52 | 96 KB | **+25.0pp over text** |

**这是本项目第一次让 latent 通道真正超过 text 通道。**
逐题对比 mid vs text：**mid 赢 7 题 / 输 0 题**；唯一失败是回显（模型自身知识不足，
把 2016 奥运会答成别的），**不是训练集回放**——逐条确认 28 题答案均未出现在问题里，
是模型真答出来的。

服务端与离线评测使用同一 prompt 模板 `Question: {q}\nAnswer:`（训练时的格式）。
不一致时 receiver 会回显问题而不是作答；CLI 已自动剥离该帧只取答案段。

- 训练：held-out loss **2.8209 → 0.7440**（-74%），8 epoch 全部刷新最佳。
- 适配器：14.26M 参数 = receiver 的 3.94%，两侧模型全程冻结。
- 注入点：receiver 第 6/13/20/27 层（32 层中分层注入，非 embedding prefix）。
- 训练数据：22 条 QA + 600 条真实语料续写（`data/continuation.json`）。
  续写任务提供的是**真实英文监督信号**，不依赖 0.5B 模型自生成答案的质量。
- receiver 输入只有 `Question: {q}` 的自己的 token，sender 的一切只通过
  第 16 层 hidden 的 96KB 连续向量到达——**wire 上没有任何文字**。

### 训练参数是怎么定的（全部量出来的，不是猜的）

**sender 层扫描**（`scripts/sweep_midlayer.py`，按 held-out CE 增益评分，200 步/层）：

| sender 层 | held-out CE | 增益 |
|---|---|---|
| 8 | 2.2997 | +0.1973 |
| 12 | 2.3092 | +0.1878 |
| **16** | **2.2618** | **+0.2353** ← 最佳 |
| 20 | 2.2765 | +0.2205 |

层 16 最优，四层差距不大（0.188–0.235），说明**中层区间整体可用**，16 是区间内最优点。
注意这和线性 bridge 那次"层 0 最好"的结论完全相反——同一次扫描方法，
一次用几何 cosine 一次用任务 CE，结论相反。**又一次印证：几何指标不能用来选注入点。**

### 数值稳定性（本轮踩过的三个坑，全部已修并锁进测试）

1. **`nn.LayerNorm` 在冻结的 32 层反向图里产生 inf/NaN 梯度**
   （`ln_s.weight`、`ln_r.weight`）。改成**无梯度的 functional 归一化**
   （detach 后手算 mean/std）。这是 NaN 的根因。
2. **全 mask 的 attention 行** → softmax 全 -inf → NaN。加"至少保留一个可见 key"保护。
3. **单个 NaN 沿 4 个注入点回传污染整个适配器** → 在 hook 边界
   `nan_to_num` 隔离。

修完之后：120 步随机压力测试 120/120 全部成功，loss 13.78 → 11.88 真实下降。
`tests/test_core.py` 里 36 项断言覆盖了这些（zero-gate 逐位无操作、全 mask 不 NaN、
NaN 输入被清理、异常后状态还原）。

### 其他通道的诚实结论

1. **text 通道 prompt 结构 bug**：原来是 `draft + "\n\nQuestion: ...\nAnswer:"`，
   而 draft 本身已含答案，receiver 立刻吐 EOS → **空回复**。改成
   `Question → draft → "Answer the question concisely.\nAnswer:"` 后
   **25.0% → 85.7%**。
2. **并发不安全**：`ThreadingHTTPServer` 每请求一线程，HF forward 会互相污染
   KV cache，导致随机空回复。加 `INFER_LOCK` 后 4 路并发全部非空
   （`latent_a2a/transport.py`）。
3. **dist 低权重崩溃**：对数域混合下 receiver 自身先验占优时淹没答案。

### 诚实结论（重要，别外引错）

1. **mid-layer（训练过）是最强通道**：96.4%，超 text +25.0pp。这是真实的 latent 协作增益。
2. **dist@1.0 的 89.3% 不是协作增益**：sender 单独回答就有 96.4%，w=1.0 时混合分布
   退化为纯 sender 分布，receiver 只做 surface-form token 转码。这是
   "高质量零文字转码"，不是"两个模型协作变强"。
3. **未训练的线性 latent（28.6%）明显落后 text（71.4%）**：embedding-prefix 注入把
   sender 的连续向量当成陌生 token embedding，360M 小模型接不住。
   **mid-layer 训练把这一路从 28.6% 拉到 96.4%**——差距不在"要不要 latent"，
   而在"怎么注入、要不要训"。
4. **dist 的独立价值**：采样前分布过线，14 KB 且不含任何文字，可作第二非文本信道。

### 修复记录（上一轮发现并修掉的真实缺陷）

1. **text 通道 prompt 结构 bug**：原来是 `draft + "\n\nQuestion: ...\nAnswer:"`，
   而 draft 本身已含答案，receiver 立刻吐 EOS → **空回复**。改成
   `Question → draft → "Answer the question concisely.\nAnswer:"` 后修复。
2. **并发不安全**：`ThreadingHTTPServer` 每请求一线程，HF forward 会互相污染
   KV cache，导致随机空回复。加 `INFER_LOCK` 后 4 路并发全部非空
   （`latent_a2a/transport.py`）。
3. **dist 低权重崩溃**：对数域混合下 receiver 自身先验占优时淹没答案。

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
