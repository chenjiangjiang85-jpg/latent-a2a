# latent-a2a · 部署与使用

一个**不传自然语言**的 agent-to-agent 通道：两个 agent 之间传中间层 hidden states，
接收方用训练过的 cross-attention adapter 在自己的第 6/13/20/27 层读取这些向量。

28 题实测：**mid 96.4%** · text 71.4% · latent(线性) 28.6% · receiver 裸跑 3.6%

网线上 `mid` 通道走 96 KB fp16，**不含任何可读文字**。

---

## 1. 需要什么

- macOS / Linux，Python 3.11+
- `pip install torch transformers numpy`（PyPI 版本即可；MPS 走 CPU 也能跑）
- 两个模型权重（二选一，见下节）：
  - sender: `Qwen2.5-0.5B-Instruct`（hidden 896）
  - receiver: `SmolLM2-360M-Instruct`（hidden 960）

权重不在包里。用 HF 镜像直接拉（国内可用）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen2.5-0.5B-Instruct          --local-dir models/Qwen2.5-0.5B-Instruct
hf download HuggingFaceTB/SmolLM2-360M-Instruct --local-dir models/SmolLM2-360M-Instruct
```

或者用官方源、或者跑 `scripts/fetch_models.py`。

---

## 2. 起服务

```bash
python3 scripts/serve_all.py
```

打印三个地址，都监听 `0.0.0.0`：

```
directory   http://0.0.0.0:18100/agents
sender      http://<HOST>:18101/.well-known/agent-card.json
receiver    http://<HOST>:18102/.well-known/agent-card.json
```

**只做 IP:端口直连。不要配域名、不要动 DNS / Cloudflare / tunnel / 路由。**

参数：`--host` `--dir-port` `--sender-port` `--receiver-port` `--mid-layer`（sender 层，默认 16）`--no-mid`（关掉 mid 通道）。

---

## 3. 用

### CLI

```bash
python3 scripts/a2a_cli.py --directory http://<IP>:18100 list
python3 scripts/a2a_cli.py --directory http://<IP>:18100 ask "谁是 Romeo and Juliet 的作者?" --channel mid
# [answer ] William Shakespeare.
```

四个通道：

| `--channel` | 机制 | 准确率 | wire |
|---|---|---|---|
| `mid`（默认） | 训练过的 cross-attention，收中间层 hidden | **96.4%** | 96 KB，无文字 |
| `text` | 普通 A2A，自然语言 | 71.4% | 258 B |
| `dist` | 采样前 top-k logprobs | ~89%（≈sender 独唱 96.4%） | 14 KB，无文字 |
| `latent` | 线性 ridge + embedding 前缀 | 28.6% | 96 KB，无文字 |

### Python

```python
import requests

D = "http://<IP>:18100"
by = {p["card"]["name"]: p["url"]
      for p in requests.get(f"{D}/agents").json()}

def ask(q, channel="mid"):
    def post(url, parts):
        r = requests.post(url, json={
            "jsonrpc": "2.0", "id": 1, "method": "tasks/send",
            "params": {"message": {"role": "user", "parts": parts}}}).json()
        return r["result"]["artifacts"][0]["parts"]

    parts = post(by["sender-qwen"], [{"type": "text", "text": q}])
    if channel != "text":
        want = {"mid": "mid", "latent": "latent", "dist": "dist"}[channel]
        parts = [p for p in parts if p["type"] == want]
    out = post(by["receiver-smolm"], parts)
    return out[0]["text"]

print(ask("谁是 Romeo and Juliet 的作者?"))
```

### 协议

A2A 1.0：JSON-RPC 2.0 over HTTP，`POST /tasks`，`GET /.well-known/agent-card.json`，
`GET /agents`。parts 类型 `text` | `latent` | `dist` | `mid`。后三者都是 base64 二进制，
`mid` 与 `latent` 共用线格式（区别只在接收端注入位置）。

---

## 4. 复现实验

```bash
python3 tests/test_core.py                    # 36 项断言
python3 scripts/eval_midlayer.py              # 四臂对比 -> data/eval_midlayer.json
python3 scripts/sweep_midlayer.py --layers 8,12,16,20 --steps 200
python3 scripts/sweep_insert.py --configs 6,13,20,27|3,8,14,20,27|10,21
python3 scripts/train_midlayer.py --epochs 40 --steps 6400 --cont-train 2900
```

---

## 5. 目录

```
latent_a2a/
  midlayer.py    GatedCrossAttention + MidLayerBridge + hook 注入 + CE 计算
  bridge.py      线性 ridge bridge（对照组）+ char-offset 对齐
  agent.py       LatentAgent：draft / respond / 四通道分发
  wire.py        pack/unpack（sha256 校验）、latent|dist|mid 三种 part
  transport.py   JSON-RPC HTTP 服务 + INFER_LOCK（并发安全）
  directory.py   agent 目录 / 发现
  client.py      Python 客户端
bridges/
  midlayer.pt            训练好的 adapter（14.26M 参数，held-out CE 0.5285）
  qwen05b_smolm2.npz     线性 bridge（last 层，对照组）
  qwen05b_smolm2_L0.npz  线性 bridge（layer 0，几何好任务差的对照组）
data/
  qa.json            28 道评测题
  continuation.json  2918 条续写训练任务
  corpus2.txt        3122 句真实语料
  eval_midlayer.json 评测结果
```

---

## 6. 三个坑（都在测试里锁住了，别改回去）

1. **`nn.LayerNorm` 不能出现在冻结 32 层反向图的可训练模块里** —— 产生 inf → NaN 梯度，
   每个 batch 全被跳过，训练零进展。改成 `s_scale/s_bias`、`r_scale/r_bias` 参数 +
   无梯度的手算归一化。
2. **全 mask 的 attention 行** → softmax 全 -inf → NaN。加"至少保留一个可见 key"。
3. **单个 NaN 沿 4 个注入点回传污染整个 adapter** → hook 边界 `nan_to_num` 隔离。

另：`transformers` 5.x 即使传 `labels=` 也不返回 `.loss`，必须自己算 CE；
读 hidden 必须传 `output_hidden_states=True` 再取 `.hidden_states[-1]`。

---

## 7. 已知边界

- 96.4% 只有 28 道题，题量小；换更大的模型对结论可能不同。
- 注入层位置 6/13/20/27 是硬编码的，`scripts/sweep_insert.py` 已就绪但未跑。
- `dist@1.0` 的 ~89% 不是协作增益（sender 自己 96.4%），它是零文字转码通道。
- 训练只用了 2918 条数据，远未饱和。