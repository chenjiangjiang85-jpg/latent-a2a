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

## 当前实测（本机 MPS，28 题三臂，greedy，`data/eval_results.json`）

| 通道 | 准确率 | recv s/case | 线上字节/case |
|---|---|---|---|
| receiver alone（裸 SmolLM2-360M） | 3.6% (1/28) | 0.08 | - |
| text handoff（Qwen 草稿 → 文本） | **32.1%** (9/28) | 0.18 | 223 B |
| **latent handoff（hidden + bridge）** | **28.6%** (8/28) | 0.44 | 95,834 B |

结论（诚实口径）：
- 两条接力通道都把小模型从 3.6% 拉到 ~30%——"大模型带小模型"的主体效应成立；
- latent 与 text 在本设置下**基本打平**（-3.5pp，28 题样本内不显著），未复现
  视频口径的"latent 高 10pp"；视频用的是更大模型对与更难任务集；
- latent 通道额外价值：wire 上没有任何文字，草稿内容只以连续向量过网
  （不可读信道），且对 sender 草稿的信息保真不依赖 token 采样。

调参 A/B 记录（8 题小样本，供复现参考）：
- prefix 位置：问题后 4/8 > 问题前 3/8 → 默认 `latent_position="after"`；
- latent 臂加 `"\nAnswer:"` 真 token cue：1/8——cue 把 receiver 锚回原生分布、
  洗掉 prefix 影响，**不要加**（agent.py 有注释）；
- 矩形 Procrustes（d_s>d_r 丢低谱）0.98 vs ridge 1.00（合成）→ 默认 ridge。

bridge 几何指标：held-out cosine ≈ 0.55（21.8k 对齐样本，896→960 线性
ridge）——这是跨模型线性互译的真实天花板，不是任务指标。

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
