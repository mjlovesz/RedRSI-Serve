---
name: codex-mock-llm
description: 让 RedRSI-Serve 的求解模型走 Codex CLI（codex 模式）：在 Windows 上启动并预检 mock LLM 服务、配置 .redrsi.env 接入、按需建立连通（ssh 端口映射是其中一个做法）、使用推荐的调查预算。
---

# Codex 模式：用 mock LLM 服务接入 Codex CLI

当用户要求 RedRSI-Serve 的 agent 走 Codex（“codex 模式”“用 codex 当 solver”“用我们本地的 LLM
服务”），或者排查这个模式下 LLM 连不上、调查总是没结论的问题时，使用本技能。这是给智能体的操作流程。

**先确认边界：**

- mock LLM 服务只做一件事：把 `POST /v1/chat/completions` 的对话渲染成一段文本，交给
  `codex exec --sandbox read-only`，把 codex 的最后一条回复原样返回。它**不**校验 JSON、**不**重试。
  JSON 抽取和重试仍然在 RedRSI-Serve 的 `llm_client.py` 里，和用普通模型 API 时完全一样。
- codex 不操作任何文件。工具由 investigator 的只读工具箱提供（`read_file_range`、`search_codebase`
  等），codex 只输出下一步的 JSON 动作。
- 服务跑在**有 Codex CLI 的 Windows 机器**上；RedRSI-Serve 控制器跑在 **Linux**（Pod 或容器）里。
  两者不一定在同一台机器，第 4 节由你判断。
- 本技能只改 LLM 端点和调查预算，不改 RunSpec、SLO、gates，也不改 `tests/`。

```text
RedRSI-Serve 控制器 (Linux)
  └─ investigator 的 ReAct 循环
        └─ HTTP  POST /v1/chat/completions  ──▶  mock LLM 服务 (Windows, 127.0.0.1:8000)
                                                    └─ 子进程: codex exec --sandbox read-only
```

## 1. 启动 LLM 服务（Windows）

在 RedRSI-Serve 仓库根目录运行，只需要 Python >= 3.9，不用装任何第三方包：

```bat
python -m redrsi_serve.mock_llm_codex --port 8000
```

只想确认环境能不能用、不真正启动：加 `--check-only`。

启动时依次做三项预检，任何一项失败都会打印“现象 + 怎么办”并以退出码 2 结束：

1. 在 PATH 里找到 codex。
2. `codex --version` 能返回。
3. 真实跑一次最简单的 `codex exec`，确认登录、网络和命令行参数都没问题。

**预检失败时，把这段报错原样给用户，按里面的提示处理。** 不要自己绕过预检；只有用户明确同意时才用
`--skip-check`（此时 codex 不可用会表现为请求返回 5xx）。

常用参数：

| 参数 | 默认 | 说明 |
| :--- | :--- | :--- |
| `--port` | 8000 | 监听端口 |
| `--host` | 127.0.0.1 | 监听地址；只有需要别的机器直连时才改 |
| `--codex` | `codex` | Codex CLI 的命令名或完整路径 |
| `--model` | `codex` | `/v1/models` 报告的名字，同时作为 `codex exec --model`；传 `""` 则不传给 codex |
| `--max-concurrency` | 4 | 同时运行的 `codex exec` 数量 |
| `--timeout` | 270 | 单次 `codex exec` 最长运行秒数 |
| `--no-output-last-message` | 关 | 这版 codex 不支持 `--output-last-message` 时使用 |
| `--ask-for-approval` | `never` | 传 `""` 则不传给 codex |
| `--codex-arg` | 无 | 追加给 `codex exec` 的参数，可重复 |
| `--check-only` / `--skip-check` | 关 | 只做预检 / 跳过预检 |

启动成功后，终端会打印一段可以直接粘贴的 `.redrsi.env` 片段。保持这个窗口开着。

验证（Windows 上另开一个窗口）：

```bat
curl http://127.0.0.1:8000/health
```

`--check-only` 已经真实调用过一次 codex，一般不需要再手工发对话请求。确需验证时：

```bat
python -c "import json,urllib.request as u; r=u.build_opener(u.ProxyHandler({})).open(u.Request('http://127.0.0.1:8000/v1/chat/completions', data=json.dumps({'model':'codex','messages':[{'role':'user','content':'Reply with exactly OK'}]}).encode(), headers={'Content-Type':'application/json'}), timeout=300); print(json.load(r)['choices'][0]['message']['content'])"
```

## 2. 让 RedRSI-Serve 用上它

在**运行 RedRSI-Serve 的环境**里，把下面几行写进 `.redrsi.env`（仓库根目录），或者导出为环境变量：

```ini
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
OPENAI_API_KEY=EMPTY
OPENAI_MODEL=codex

# 连续对话：investigator 把之前的步骤作为真实的 assistant / user 消息发出去
REDRSI_LLM_MULTI_TURN=1

# codex 每一步比普通模型慢，调查预算要放宽（推荐值）
REDRSI_INV_SOFT_STEPS=6
REDRSI_INV_SOFT_SEC=300
REDRSI_INV_HARD_STEPS=15
REDRSI_INV_HARD_SEC=900
REDRSI_INV_LLM_TIMEOUT_SEC=300
```

各项的含义：

| 变量 | 默认 | 含义 |
| :--- | :--- | :--- |
| `REDRSI_LLM_MULTI_TURN` | 关 | 开启后调查步骤带完整对话历史；不设则保持原来的单轮 prompt，用普通模型 API 的那套行为不变 |
| `REDRSI_INV_LLM_TIMEOUT_SEC` | 120 | 调查步骤单次 HTTP 超时。**必须大于服务的 `--timeout`**，否则客户端先放弃，codex 进程还在占并发槽 |
| `REDRSI_INV_SOFT_STEPS` / `SOFT_SEC` | 来自工作流配置 | 调查的软预算，用完只能靠 `extend_budget` 申请 |
| `REDRSI_INV_HARD_STEPS` / `HARD_SEC` | 来自工作流配置 | 调查的硬上限，到了就按证据不足结束 |
| `REDRSI_INV_STEP_CHARS` | 6000 | 单次工具结果回灌给模型的上限（原来写死 600） |
| `REDRSI_INV_CONTEXT_CHARS` | 40000 | 整次调查回灌历史的总量上限，超出时从最早的开始丢 |
| `REDRSI_INV_PRIOR_STEPS` | 6 | 单轮模式下 `prior_steps` 保留最近几步 |

不设任何预算变量时，走 codex 很可能两三步就被硬预算截断成 `insufficient_evidence`。

然后照常预检并启动：

```bash
./redrsi-serve doctor --json --check-api
```

确认 `llm_api.configured` 和 `llm_api.reachable` 都是 true 再启动。启动流程按 `AGENTS.md`；
需要按冻结的 SLO 运行时走 `redrsi-run-spec` 技能，本技能不替代它。

## 3. 运行中怎么判断它在正常工作

- 每次对话留痕在 `runs/latest/nested_workflows/<agent>/round_XXX/analyze_conversation.md`，
  能看到每一步发给 codex 的完整对话和 codex 的原始回复。
- `runs/latest/nested_workflows/<agent>/round_XXX/investigate/investigation_report.json` 里的
  `stop_reason` 如果总是 `time_budget_reached`，说明预算还是太小，按第 2 节调大。
- codex 输出不是合法 JSON 时，客户端会自动重试 3 次。留痕里频繁出现这种回复，就去看服务窗口的输出。

## 4. 连通性（按情况判断，建完必须验证）

**你来判断 RedRSI-Serve 和 LLM 服务是否在同一台机器，不要预设。** 判断依据：

- 在运行 RedRSI-Serve 的环境里看 `uname -a`、有没有 `/.dockerenv`、`hostname`。
- 不确定怎么连时，向用户要连接方式（ssh 别名、是否隔着容器）。不要猜主机名，也不要碰凭据。

**情况 A：同一台机器。** 什么都不用做，`.redrsi.env` 里就写 `http://127.0.0.1:8000/v1`。

**情况 B：RedRSI-Serve 在远程 Pod 上，LLM 服务在你的 Windows 上。** 用反向端口映射，让 Pod 上的
`127.0.0.1:8000` 指向你 Windows 上的服务。在 **Windows** 上运行并保持窗口开着：

```bat
ssh -N -o ServerAliveInterval=30 -R 8000:127.0.0.1:8000 <pod>
```

Pod 上的 `.redrsi.env` 仍然写 `http://127.0.0.1:8000/v1`。Pod 上 8000 被占用就换一个：
`-R 18000:127.0.0.1:8000`，Pod 上对应写 `http://127.0.0.1:18000/v1`。这需要 Pod 的 sshd 允许端口转发。

**情况 C：RedRSI-Serve 在容器里，ssh 只能到宿主机。** 情况 B 的隧道默认只绑在宿主机的 `127.0.0.1`，
容器里访问不到。可选做法：容器用 host 网络；或让隧道绑到宿主机上容器能路由到的地址（需要 sshd
`GatewayPorts clientspecified`，例如 `-R 0.0.0.0:8000:127.0.0.1:8000`）；或在容器里再建一跳。
无论哪种，**在容器里**用下面的命令验证通过再继续。

**情况 D：反过来，RedRSI-Serve 在本机、LLM 服务在另一台机器。** 用正向映射：
`ssh -N -L 8000:127.0.0.1:8000 <llm-host>`。

**验证一律在 RedRSI-Serve 所在的环境里做**（不是在 Windows 上）：

```bash
curl -sS -m 8 http://127.0.0.1:8000/health
curl -sS -m 300 http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"codex","messages":[{"role":"user","content":"Reply with exactly OK"}]}'
```

两条都通了，再跑第 2 节的 `doctor --check-api`。

按现象找原因：

| 现象 | 多半是 |
| :--- | :--- |
| `Connection refused` | 隧道没建、端口写错，或 Windows 上的服务没启动 |
| ssh 报 `remote port forwarding failed for listen port 8000` | Pod 上这个端口已被占用，换端口 |
| 请求一直卡到超时 | Windows 侧没监听这个端口，或中间有防火墙 |
| `502 codex_exec_failed` | codex 本身出错，看 Windows 上服务窗口的输出，常见是登录或网络 |
| `503 server_busy` | 并发槽满了，调大 `--max-concurrency`，或减少同时跑的 agent |
| `504 codex_timeout` | 单次 codex 太慢，调大 `--timeout`，同时把 `REDRSI_INV_LLM_TIMEOUT_SEC` 调得更大 |
| `doctor` 报连不上 | `.redrsi.env` 不在 RedRSI-Serve 仓库根目录，或 `OPENAI_BASE_URL` 多写/漏写了 `/v1` |

## 5. 注意事项

- 不同版本的 Codex CLI，`codex exec` 的参数有差异，以 `codex exec --help` 为准。预检会指出是哪个参数
  不被支持，以及用哪个开关规避。
- 关掉隧道窗口连接就断了。最简单的做法是让那个窗口一直开着；不要假设 Windows 上的 ssh 支持 `-f` 后台运行，
  要后台跑就先在这台机器上确认可行。
- 服务不校验 `Authorization`，`OPENAI_API_KEY=EMPTY` 即可。不要把真实密钥写进配置或日志。
- `--host` 默认只监听本机。改成 `0.0.0.0` 意味着同网段的机器都能调用你的 Codex 额度，改之前和用户确认。
