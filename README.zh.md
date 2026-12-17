[![Memori Labs](https://images.memorilabs.ai/banner-dark-large.jpg)](https://memorilabs.ai/)

<p align="center">
  <strong>记住智能体所做之事，而不止所言之语。</strong>
</p>

<p align="center">
  <i>Memori 可直接接入您现有的软件与基础设施。它不绑定特定大语言模型（LLM）、数据存储或开发框架，能够无缝融入您已设计好的系统架构。</i>
</p>

<p align="center">
  <strong>→ <a href="https://memorilabs.ai/docs/memori-cloud/">Memori Cloud</a></strong> — 零配置即刻启用。获取 API Key，数分钟内即可开始构建。
</p>
<p align="center">
  <a href="https://trendshift.io/repositories/15435" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15435" alt="MemoriLabs%2FMemori | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

<p align="center"><a href="https://badge.fury.io/py/memori"><img src="https://badge.fury.io/py/memori.svg" alt="PyPI version"></a> <a href="https://www.npmjs.com/package/@memorilabs/memori"><img src="https://img.shields.io/npm/v/@memorilabs/memori.svg" alt="NPM version"></a> <a href="https://pepy.tech/projects/memori"><img src="https://static.pepy.tech/badge/memori" alt="Downloads"></a> <a href="https://opensource.org/license/apache-2-0"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License"></a> <a href="https://discord.gg/abD4eGym6v"><img src="https://img.shields.io/discord/1042405378304004156?logo=discord" alt="Discord"></a></p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <a href="https://github.com/MemoriLabs/Memori/stargazers">
    <img src="https://img.shields.io/badge/⭐%20Give%20a%20Star-Support%20the%20project-orange?style=for-the-badge" alt="Give a Star">
  </a>
</p>

<p align="center">
  <strong>选择经得起实战检验的高性能记忆层</strong>
</p>



[![Memori Labs](images/stats.png)](https://memorilabs.ai/benchmark)

<hr>

## 快速开始

### 安装

<details>
<summary><b>TypeScript SDK</b></summary>

```bash
npm install @memorilabs/memori
```
</details>

<details>
<summary><b>Python SDK</b></summary>

```bash
pip install memori
```
</details>

### 快速上手

前往 [app.memorilabs.ai](https://app.memorilabs.ai) 注册账号并获取 Memori API Key 即可开始构建。完整文档请参阅：[memorilabs.ai/docs/memori-cloud/](https://memorilabs.ai/docs/memori-cloud/)。

设置环境变量 `MEMORI_API_KEY` 与您的 LLM API Key（例如 `OPENAI_API_KEY`），随后运行以下代码：

<details>
<summary><b>TypeScript SDK</b></summary>

```typescript
import { OpenAI } from 'openai';
import { Memori } from '@memorilabs/memori';

// Requires MEMORI_API_KEY and OPENAI_API_KEY in your environment
const client = new OpenAI();
const mem = new Memori().llm
  .register(client)
  .attribution('user_123', 'support_agent');

async function main() {
  await client.chat.completions.create({
    model: 'gpt-4o-mini',
    messages: [{ role: 'user', content: 'My favorite color is blue.' }],
  });
  // Conversations are persisted and recalled automatically in the background.

  const response = await client.chat.completions.create({
    model: 'gpt-4o-mini',
    messages: [{ role: 'user', content: "What's my favorite color?" }],
  });
  // Memori recalls that your favorite color is blue.
}
```
</details>

<details>
<summary><b>Python SDK</b></summary>

```python
from memori import Memori
from openai import OpenAI

# Requires MEMORI_API_KEY and OPENAI_API_KEY in your environment
client = OpenAI()
mem = Memori().llm.register(client)

mem.attribution(entity_id="user_123", process_id="support_agent")

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "My favorite color is blue."}]
)
# Conversations are persisted and recalled automatically.

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "What's my favorite color?"}]
)
# Memori recalls that your favorite color is blue.
```
</details>

## 探索记忆数据

通过 [控制台（Dashboard）](https://app.memorilabs.ai) 查看并管理您的 Memories（记忆列表）、Analytics（分析统计）、Playground（交互测试场）和 API Keys。

> [!TIP]
> 想要使用您自己的数据库？请参阅 Memori BYODB（自带数据库）文档：
> [https://memorilabs.ai/docs/memori-byodb/](https://memorilabs.ai/docs/memori-byodb/)。
> 若需用于测试的临时 BYODB 开发数据库，请参阅 TiDB Zero 配置指南：[docs/memori-byodb/databases/tidb.mdx](docs/memori-byodb/databases/tidb.mdx)。

## LoCoMo 基准测试

Memori 在长对话记忆评估基准测试 LoCoMo 上取得了 **87% 的综合准确率**，同时每次查询平均仅消耗 **721 个 Token**。这仅为**全上下文占用（full-context footprint）的 2.8%**，充分证明结构化记忆能够在不往每次请求中塞入庞大提示词的前提下，完好保留推理质量。

与其他基于检索的记忆系统相比，Memori 的表现超越了 Zep、LangMem 和 Mem0，同时相比 **Zep 减少了约 67% 的提示词体积**，且相比**全上下文提示将上下文开销降低了超过 36 倍**。

阅读 [基准测试概览](docs/memori-cloud/benchmark/overview.mdx)、查看 [详细结果](docs/memori-cloud/benchmark/results.mdx)，或下载 [研究论文](https://arxiv.org/abs/2603.19935)。

!["Memori's average accuracy along with the standard deviation"](images/benchmark.png)

## OpenClaw（为您的网关提供持久化记忆）

默认情况下，OpenClaw 智能体在跨会话时会遗忘之前的一切内容。Memori 插件解决了这一痛点：它会在每轮交互后自动从对话和智能体执行过程中捕获结构化记忆（包括工具调用、决策过程及执行结果），并供智能体按需召回。

您无需修改任何智能体代码或提示词。该插件直接挂载至 OpenClaw 的生命周期，开箱即用即可获得结构化记忆、智能体自主控制的记忆召回以及高级记忆增强（Advanced Augmentation）能力。

```bash
openclaw plugins install @memorilabs/openclaw-memori
openclaw plugins enable openclaw-memori

openclaw memori init \
  --api-key "YOUR_MEMORI_API_KEY" \
  --entity-id "your-app-user-id" \
  --project-id "my-project"

openclaw gateway restart
```

有关安装与配置方式，请参阅 [OpenClaw 快速入门](docs/memori-cloud/openclaw/quickstart.mdx)；有关架构与生命周期详情，请参阅 [OpenClaw 概览](docs/memori-cloud/openclaw/overview.mdx)。

## Hermes Agent（持久化记忆提供方）

Memori 同样作为 Hermes Agent 的记忆提供方（memory provider）发布。它可在后台自动捕获已完成的对话，并为 Hermes 提供显式的 `memori_recall` 与 `memori_recall_summary` 工具，实现由智能体自主控制的记忆召回。

```bash
pip install hermes-memori
hermes-memori install

hermes config set memory.provider memori
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
mkdir -p "$HERMES_HOME"
echo "MEMORI_API_KEY=YOUR_MEMORI_API_KEY" >> "$HERMES_HOME/.env"
echo "MEMORI_ENTITY_ID=your-app-user-id" >> "$HERMES_HOME/.env"
```

`MEMORI_PROJECT_ID` 为可选项；若未指定，该提供方将默认使用 Hermes 当前活跃的项目上下文进行作用域隔离。

有关安装与配置方式，请参阅 [Hermes 快速入门](docs/memori-cloud/hermes/quickstart.mdx)；有关架构与生命周期详情，请参阅 [Hermes 概览](docs/memori-cloud/hermes/overview.mdx)。

## MCP（一条命令连接您的智能体）

您的智能体总是在不同会话之间遗忘上下文？Memori 可以彻底解决这一问题。它会记住您的技术栈、代码规范和个人工作习惯，让您无需反复重申要求。

无论个人开发者还是团队均适用：您的智能体会随时间推移不断学习您的编程模式、代码审阅偏好与项目约定；对于团队而言，这意味着新加入的工程师从入职第一天起就能共享团队上下文，而不必花上数月时间去摸索口口相传的隐性经验。

如果您正在使用 Claude Code、Cursor、Codex、Warp 或 Antigravity，无需集成任何 SDK，即可直接连接 Memori：

```bash
claude mcp add --transport http memori https://api.memorilabs.ai/mcp/ \
  --header "X-Memori-API-Key: ${MEMORI_API_KEY}" \
  --header "X-Memori-Entity-Id: your_username" \
  --header "X-Memori-Process-Id: claude-code"
```

如需在 Cursor、Codex、Warp 等其他客户端中配置，请参阅 [MCP 客户端配置指南](docs/memori-cloud/mcp/client-setup.mdx)。

## 归属标识（Attribution）

为了充分发挥 Memori 的能力，您需要将 LLM 交互归属到特定的**实体（entity）**（可理解为人物、地点或事物，例如某位用户）以及**进程（process）**（可理解为您的智能体、LLM 交互流程或应用程序）。

如果未提供任何归属标识，Memori 将无法为您构建记忆。

<details>
<summary><b>TypeScript SDK</b></summary>

```typescript
mem.attribution("12345", "my-ai-bot");
```
</details>

<details>
<summary><b>Python SDK</b></summary>

```python
mem.attribution(entity_id="12345", process_id="my-ai-bot")
```
</details>

## 会话管理

Memori 使用会话（Session）将您的多次 LLM 交互关联在一起。例如，当您有一个执行多步任务的智能体时，通常希望这些步骤记录在同一个会话中。

默认情况下，Memori 会自动为您管理会话状态，但您也可以通过执行以下方法开启新会话或手动覆盖当前会话：

<details>
<summary><b>TypeScript SDK</b></summary>

```typescript
mem.resetSession();
// or
mem.setSession(sessionId);
```
</details>

<details>
<summary><b>Python SDK</b></summary>

```python
mem.new_session()
# or
mem.set_session(session_id)
```
</details>

## 支持的 LLM

- Anthropic
- Bedrock
- DeepSeek
- Gemini
- Grok (xAI)
- OpenAI（Chat Completions 与 Responses API）

*（支持非流式、流式、同步及异步调用）*

## 支持的框架

- Agno
- LangChain
- Pydantic AI

## 支持的平台

- DeepSeek
- Nebius AI Studio

## 示例项目

如需更多示例代码与演示案例，请查看 [Memori Cookbook](https://github.com/MemoriLabs/memori-cookbook)。

## Memori 高级记忆增强

Memori 会在多个不同层级上跟踪并管理记忆：

- **entity（实体）**：可理解为人物、地点或事物，例如某位用户
- **process（进程）**：可理解为您的智能体、LLM 交互流程或应用程序
- **session（会话）**：当前在实体、进程与 LLM 之间发生的连续交互

[Memori 高级记忆增强](docs/memori-cloud/concepts/advanced-augmentation.mdx) 会在以上每个层级提取并增强以下维度的结构化信息：

- attributes（属性）
- events（事件）
- facts（事实）
- people（人物关系）
- preferences（偏好习惯）
- relationships（关系网络）
- rules（规则约束）
- skills（技能专长）

Memori 能够深入理解您的用户是谁、您的智能体负责处理哪些任务，并在两者之间构建无与伦比的上下文关联。所有增强处理均在后台异步完成，**不会引入任何额外延迟**。

默认情况下，无需账号即可使用 Memori 高级记忆增强，但会受到速率限制。当您需要更高配额时，可 [注册 Memori 高级记忆增强账号](https://app.memorilabs.ai/signup) 或使用 Memori CLI：

```bash
# Install the CLI via pip to manage your account
python -m memori sign-up <email_address>
```

Memori 高级记忆增强对开发者永久免费！

获取 API Key 后，请设置以下环境变量（Python 与 TypeScript SDK 通用）：

```bash
export MEMORI_API_KEY=[api_key]
```

Memori CLI 会优先读取您导出的环境变量，对于缺失的配置项则会从运行命令所在目录下的 `.env` 文件中读取补全。

## 配额管理

您可以随时通过 Memori CLI（同时适用于两套 SDK）查看当前配额使用情况：

```bash
python -m memori quota
```

您也可以直接登录 [https://app.memorilabs.ai/](https://app.memorilabs.ai/) 查看账户状态。如果已达到 IP 地址配额上限，请注册账号并获取 API Key 以提升额度。

当您的 API Key 超出配额限制时，我们会通过邮件向您发送通知。

## 命令行界面（CLI）

Memori CLI 是跨所有 SDK 管理您的账号、密钥与配额的统一命令行工具。如需使用，请在终端运行以下命令：

```bash
# Requires Python installed
python -m memori
```

运行后将显示所有可用命令菜单。有关 Memori CLI 功能的更多说明，请参阅 [命令行界面文档](docs/memori-byodb/concepts/cli-quickstart.mdx)。

## 参与贡献

我们热烈欢迎来自社区的贡献！有关以下内容的详细说明，请参阅我们的 [贡献指南](https://github.com/MemoriLabs/Memori/blob/main/CONTRIBUTING.md)：

- 配置本地开发环境
- 代码风格与规范
- 提交 Pull Request 流程
- 报告问题与缺陷

---

## 技术支持

- [**Memori Cloud 文档**](https://memorilabs.ai/docs/memori-cloud)
- [**Memori BYODB 文档**](https://memorilabs.ai/docs/memori-byodb)
- [**Discord**](https://discord.gg/FpytKAxnFb)
- [**Issues**](https://github.com/MemoriLabs/Memori/issues)
---

## Memori 企业版（Enterprise）

Memori 企业版专为运行生产级智能体的企业打造，尤其适用于内部软件开发生命周期（SDLC）等高并发、高频调用场景。

近期，一家使用 AI 智能体自动化执行 QA 测试的大型项目管理平台曾因智能体“跨会话失忆”面临严重的效率瓶颈，导致重复消耗了海量不必要的工具调用。

通过在安全隔离的私有 VPC 中集成 Memori 智能体原生记忆层，该平台持续捕获并沉淀执行轨迹，消除重复探索，并实现跨运行轮次的持续自我改进。

该部署落地取得了显著成效：
- 仅在单一 QA 自动化工作流上，每年即节省 **210 万美元** Token 成本
- 带来可观的综合隐性回报，包括准确率提升、响应延迟降低以及人工介入（human-in-the-loop）审阅工作量大幅减少

基于这一成功实践，该企业目前已规划了另外四条高优先级智能体工作流以进一步接入 Memori。

如需了解或预约企业版预览体验，请发送邮件至 hello@memorilabs.ai 与我们联系。

---

## 开源协议

Apache 2.0 — 详情请参阅 [LICENSE](https://github.com/MemoriLabs/Memori/blob/main/LICENSE)

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月17日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
