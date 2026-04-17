# 基于 LangGraph 的聊天机器人

本项目实现了一个具备上下文记忆与结构化数据持久化的多轮对话聊天机器人，遵循 `prompt_md/combined_design.md` 中的技术设计。

## 功能特性

- **多轮对话**：完整的上下文记忆能力
- **智能上下文裁剪**：当对话历史超出限制时自动修剪早期消息
- **结构化数据提取**：从对话中提取用户个人信息（姓名、关系、偏好等）
- **持久化记忆**：使用 SQLite 保存对话状态，重启后不丢失
- **档案注入**：将提取的结构化信息作为系统提示注入后续对话

## 技术栈

- **LangGraph**：构建对话流程图
- **LangChain**：LLM 调用与消息处理
- **DeepSeek API**：大模型服务（兼容 OpenAI API）
- **SQLite**：状态持久化存储

## 快速开始

### 1. 环境准备

确保已安装 Python 3.8+ 和 conda（可选）。

```bash
# 克隆项目（如果未克隆）
git clone <repository-url>
cd chat-agent

# 创建并激活 conda 环境（推荐）
conda create -n agent python=3.10
conda activate agent

# 或使用虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 API 密钥

设置 DeepSeek API 密钥环境变量：

```bash
# Linux/Mac
export DEEPSEEK_API_KEY="your-api-key-here"

# Windows (CMD)
set DEEPSEEK_API_KEY=your-api-key-here

# Windows (PowerShell)
$env:DEEPSEEK_API_KEY="your-api-key-here"
```

或在代码中直接设置（不推荐）。

### 4. 运行聊天机器人

```bash
python chatbot.py
```

## 使用示例

```
==================================================
基于 LangGraph 的聊天机器人
功能：上下文记忆、结构化数据持久化、智能裁剪
输入 'quit' 或 'exit' 退出
==================================================

你：我叫小明
机器人：你好小明！很高兴认识你。

你：我喜欢编程和读书
机器人：很棒的兴趣爱好！编程和读书都能让人不断进步。

你：刚才我说我叫什么？
机器人：你刚才说你叫小明。

你：退出
再见！
```

## 项目结构

```
chat-agent/
├── chatbot.py              # 主程序
├── requirements.txt        # Python 依赖
├── README.md              # 本文档
└── prompt_md/
    └── combined_design.md # 技术设计文档
```

## 架构设计

### 状态图

机器人采用三节点循环图结构：

1. **预处理节点** (`preprocess_node`)：裁剪上下文并注入用户档案
2. **聊天节点** (`chatbot_node`)：调用 LLM 生成回复
3. **事实提取节点** (`extract_facts_node`)：从对话中提取结构化信息

### 状态定义

```python
class State(TypedDict):
    messages: List[BaseMessage]          # 对话历史
    user_profile: Dict[str, Any]        # 结构化事实存储
    session_summary: Optional[str]      # 被裁剪消息的摘要
    processed_context: Optional[List[BaseMessage]]  # 预处理后的上下文
```

### 持久化机制

使用 LangGraph 的 `SqliteSaver` 实现状态持久化：
- 每个会话通过 `thread_id` 标识
- 每次图执行后状态自动保存
- 重启应用后可恢复完整对话历史

## 高级配置

### 调整上下文长度

在 `chatbot.py` 的 `preprocess_node` 函数中修改 `max_tokens` 参数：

```python
trimmed_messages = trim_messages(
    messages,
    max_tokens=4000,  # 调整为模型实际支持的 token 数
    strategy="last",
    token_counter=...
)
```

### 修改事实提取字段

在 `extract_facts_node` 中修改提示词模板，调整提取的字段：

```python
extraction_prompt = ChatPromptTemplate.from_messages([
    SystemMessage(content="""... 你的提取规则 ..."""),
    # ...
])
```

### 更换模型

修改 `create_deepseek_chat_model` 函数以支持其他模型：

```python
def create_chat_model():
    # 使用 OpenAI 官方模型
    return ChatOpenAI(
        model="gpt-4",
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.7
    )
    
    # 或其他兼容 OpenAI API 的模型
```

## 故障排除

### 导入错误

确保已安装正确版本的包：

```bash
pip install --upgrade langchain langchain-openai langgraph
```

### API 连接失败

1. 检查 `DEEPSEEK_API_KEY` 环境变量是否正确设置
2. 确认网络连接正常
3. 验证 API 密钥是否有足够余额

### 内存数据库丢失

默认使用内存 SQLite 数据库（`:memory:`），程序关闭后数据丢失。若要持久化保存，修改 `build_graph` 函数：

```python
# 使用文件数据库
memory = SqliteSaver.from_conn_string("chatbot_state.db")
```

## 扩展方向

本项目为学习 LangGraph 的基础模板，可扩展为：

1. **多智能体系统**：添加多个专业节点（搜索、计算、分析等）
2. **工具调用**：集成外部 API 和工具
3. **条件路由**：根据用户意图分流到不同处理分支
4. **流式输出**：实现逐字输出效果
5. **前端界面**：添加 Web 或桌面界面

## 许可证

MIT License

## 致谢

- 基于 [LangGraph](https://langchain-ai.github.io/langgraph/) 构建
- 使用 [DeepSeek](https://www.deepseek.com/) 大模型服务
- 设计文档参考 Anthropic 技术文档风格