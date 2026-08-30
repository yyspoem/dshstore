# dsh-memory

会话记忆插件：让 DeepSeek Harness 记住你聊过什么。

- 每轮对话自动提取 3–5 个关键词，内部记录为一条记忆，按时间排序
- 提供 `memory_recall` 工具：模型在需要回忆过往时调用，按相似度返回最相关的历史记忆
- 回答中可自然提及旧话题（如"你上次提过…"）

## 特性

- **零 token 成本**：关键词提取与相似度匹配均为本地确定性算法（无 LLM 调用）
- **本地持久化**：记忆存储在 `D:\插件\memory\memory.json`（可用 `DSH_MEMORY_DIR` 覆盖）
- **不注入消息**：采用工具召回模式，不污染用户消息、不影响请求稳定性
- **纯文本模型可用**：不依赖视觉/多模态能力

## 安装

```sh
dsh plugin --profile web add dsh-memory
```

重启 dsh 后生效。

## 配置

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `DSH_MEMORY_DIR` | `D:\插件\memory` | 记忆存储目录 |

## License

MIT
