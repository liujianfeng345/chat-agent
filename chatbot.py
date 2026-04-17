#!/usr/bin/env python3
"""
基于 LangGraph 的聊天机器人，具备上下文裁剪与结构化数据持久化功能。
遵循 prompt_md/combined_design.md 中的设计。
"""

import os
import sys
import json
import re
from typing import List, Optional, Dict, Any
from typing_extensions import TypedDict, Annotated

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Checkpointer
from langgraph.checkpoint.sqlite import SqliteSaver


# 从环境变量获取 DeepSeek API 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise ValueError("请设置环境变量 DEEPSEEK_API_KEY")


def safe_print(text: str, end: str = "\n", flush: bool = False) -> None:
    """
    安全打印函数，处理 Windows 控制台的编码问题

    Windows 控制台默认使用 GBK 编码，可能无法打印某些 Unicode 字符。
    此函数尝试编码为 GBK，替换无法编码的字符。
    """
    try:
        # 尝试直接打印
        print(text, end=end, flush=flush)
    except UnicodeEncodeError:
        # 如果失败，尝试编码并替换错误字符
        try:
            encoded = text.encode(sys.stdout.encoding or 'gbk', errors='replace')
            decoded = encoded.decode(sys.stdout.encoding or 'gbk')
            print(decoded, end=end, flush=flush)
        except:
            # 最后手段：移除非 ASCII 字符
            ascii_text = ''.join(c if ord(c) < 128 else '?' for c in text)
            print(ascii_text, end=end, flush=flush)


# 状态定义
class State(TypedDict):
    """在图中流转的状态"""
    messages: Annotated[List[BaseMessage], add_messages]   # 原始对话流
    user_profile: Dict[str, Any]                           # 结构化事实存储
    session_summary: Optional[str]                         # 可选：被裁剪消息的摘要
    processed_context: Optional[List[BaseMessage]]         # 预处理后的上下文（临时字段）


# 初始化 LLM 模型（使用 DeepSeek，兼容 OpenAI API）
def create_deepseek_chat_model():
    """创建 DeepSeek 聊天模型实例"""
    return ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base="https://api.deepseek.com",
        temperature=0.7,
        max_tokens=2048,
    )


# 节点函数
def preprocess_node(state: State) -> Dict[str, Any]:
    """
    预处理节点：上下文裁剪与档案注入

    1. 检查 messages 长度，如果超过阈值则裁剪
    2. 将 user_profile 格式化为系统提示注入
    3. 返回 processed_context 供聊天节点使用
    """
    safe_print("-- 节点: preprocess_node --")
    from langchain_core.messages import trim_messages

    messages = state.get("messages", [])
    user_profile = state.get("user_profile", {})
    session_summary = state.get("session_summary")

    # 1. 上下文裁剪（保留最近20条消息，可根据需要调整）
    # 使用 LangChain 的 trim_messages 工具
    trimmed_messages = trim_messages(
        messages,
        max_tokens=4000,  # 假设模型上下文为 4000 token
        strategy="last",   # 保留最近的消息
        token_counter=lambda msgs: sum(len(str(m.content)) for m in msgs) // 4  # 简单估算
    )

    # 2. 构建系统提示，注入用户档案
    profile_text = "已知用户信息："
    if user_profile:
        for key, value in user_profile.items():
            if isinstance(value, list):
                value_str = "，".join(value)
                profile_text += f"{key}-{value_str}；"
            else:
                profile_text += f"{key}-{value}；"
    else:
        profile_text += "暂无。"

    # 如果需要，添加会话摘要
    if session_summary:
        profile_text += f"\n会话摘要：{session_summary}"

    system_message = SystemMessage(content=profile_text)

    # 3. 组装最终上下文：系统消息 + 裁剪后的历史消息
    processed_context = [system_message] + trimmed_messages

    return {
        "processed_context": processed_context,
        # 保持原始状态不变
        "messages": messages,
        "user_profile": user_profile,
        "session_summary": session_summary
    }


def chatbot_node(state: State) -> Dict[str, Any]:
    """
    聊天生成节点：调用 LLM 生成回复

    使用预处理后的上下文生成回复
    """
    safe_print("-- 节点: chatbot_node --")
    processed_context = state.get("processed_context", [])
    if not processed_context:
        # 如果没有预处理上下文，使用原始消息
        processed_context = state.get("messages", [])

    # 初始化模型
    llm = create_deepseek_chat_model()

    # 调用模型生成回复
    response = llm.invoke(processed_context)

    # 返回新消息（add_messages 会自动追加）
    return {"messages": [response]}


def extract_facts_node(state: State) -> Dict[str, Any]:
    """
    事实提取节点：从最近对话中提取结构化信息

    分析最近的对话，更新 user_profile
    """
    safe_print("-- 节点: extract_facts_node --")
    from langchain_core.prompts import ChatPromptTemplate

    messages = state.get("messages", [])
    user_profile = state.get("user_profile", {})

    # 只分析最近5条消息（可根据需要调整）
    recent_count = 5
    recent_messages = messages[-recent_count:] if len(messages) >= recent_count else messages

    if not recent_messages:
        return {"user_profile": user_profile}

    # 构建事实提取提示
    extraction_prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="""你是一个信息提取助手。请从对话中提取关于用户的个人信息。

        提取的信息包括但不限于：
        1. 姓名（name）
        2. 人际关系（relations）
        3. 喜好偏好（preferences）
        4. 其他关键事实

        请以严格的 JSON 格式输出，只包含以下字段, 不要添加任何额外文字、注释或 Markdown 标记：
        {
            "name": "",
            "relations": [],
            "preferences": [],
            "other_facts": {}
        }
        如果某项信息不存在，请使用空字符串 "" 或空数组 []。
        只提取用户明确陈述或暗示的事实，不要推断。"""),
        HumanMessage(content=f"请从以下对话中提取用户信息：\n\n{recent_messages}")
    ])

    # 初始化提取用的模型（可以使用同一个模型）
    llm = create_deepseek_chat_model()

    try:
        # 调用模型提取信息
        extraction_response = llm.invoke(extraction_prompt.format_messages())
        response_text = extraction_response.content.strip()
        # print("response_text", response_text)
        # 移除 ```json ... ``` 或 ``` ... ```
        code_block_pattern = r'```(?:json)?\s*\n?(.*?)\n?```'
        match = re.search(code_block_pattern, response_text, re.DOTALL)
        if match:
            response_text = match.group(1).strip()
        # print("response_text", response_text)

        # 健壮的 JSON 解析
        extracted_json = {}

        # 方法1：尝试直接解析整个响应
        try:
            extracted_json = json.loads(response_text)
        except json.JSONDecodeError:
            # 方法2：尝试提取 JSON 对象
            json_pattern = r'\{[^{}]*\}'
            matches = re.finditer(json_pattern, response_text, re.DOTALL)
            for match in matches:
                try:
                    candidate = match.group()
                    parsed = json.loads(candidate)
                    # 验证是否包含预期字段
                    if any(key in parsed for key in ["name", "relations", "preferences", "other_facts"]):
                        extracted_json = parsed
                        break
                except json.JSONDecodeError:
                    continue

        # 如果仍未解析成功，使用空字典
        if not extracted_json:
            safe_print("警告：无法解析事实提取响应，使用空结果")
            extracted_json = {}

        # 合并到现有档案（最新信息优先）
        updated_profile = user_profile.copy()
        for key, value in extracted_json.items():
            # 跳过空值
            if not value:
                continue

            # 特殊处理列表类型字段
            if key == "relations" or key == "preferences":
                if not isinstance(value, list):
                    value = [value] if value else []
                # 确保每个元素都是字符串
                value = [str(item) for item in value if item]

                # 与现有列表合并（去重）
                existing = updated_profile.get(key, [])
                if isinstance(existing, list):
                    updated_profile[key] = list(set(existing + value))
                else:
                    updated_profile[key] = value
            elif key == "name":
                # 姓名直接覆盖
                if isinstance(value, str) and value.strip():
                    updated_profile[key] = value.strip()
            else:
                # 其他字段直接覆盖
                updated_profile[key] = value

    except Exception as e:
        safe_print(f"事实提取失败：{e}")
        import traceback
        traceback.print_exc()
        updated_profile = user_profile
    print("user_profile", updated_profile)
    return {"user_profile": updated_profile}


def build_graph(checkpointer: Checkpointer) -> StateGraph:
    """构建并编译 LangGraph"""

    # 创建图
    workflow = StateGraph(State)

    # 添加节点
    workflow.add_node("preprocess", preprocess_node)
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("extract_facts", extract_facts_node)

    # 添加边
    workflow.add_edge(START, "preprocess")
    workflow.add_edge("preprocess", "chatbot")
    workflow.add_edge("chatbot", "extract_facts")
    workflow.add_edge("extract_facts", END)

    # 编译图（启用内存检查点）
    # 使用 InMemorySaver 作为检查点保存器（线程安全，但重启后数据丢失）
    # memory = InMemorySaver()
    graph = workflow.compile(checkpointer=checkpointer)

    return graph


def main():
    """主交互循环"""
    safe_print("=" * 50)
    safe_print("基于 LangGraph 的聊天机器人")
    safe_print("功能：上下文记忆、结构化数据持久化、智能裁剪")
    safe_print("输入 'quit' 或 'exit' 退出")
    safe_print("=" * 50)

    # 构建图
    db_path = "chatbot_checkpoints.db"
    with SqliteSaver.from_conn_string(db_path) as checkpointer:
        graph = build_graph(checkpointer)

        # 初始状态
        initial_state = {
            "messages": [],
            "user_profile": {},
            "session_summary": None,
            "processed_context": None
        }

        # 会话ID（用于持久化）
        thread_id = "default_session"

        # 交互循环
        while True:
            try:
                # 获取用户输入
                user_input = input("\n你：").strip()

                if user_input.lower() in ["quit", "exit", "退出"]:
                    safe_print("再见！")
                    break

                if not user_input:
                    continue

                # 创建用户消息
                user_message = HumanMessage(content=user_input)

                # 调用图（流式执行）
                config = {"configurable": {"thread_id": thread_id}}

                # 尝试从检查点获取当前状态
                try:
                    current_state = graph.get_state(config)
                    # print("current_state", current_state)
                    # 如果已有状态，只需传入新消息
                    if current_state and current_state.values:
                        inputs = {"messages": [user_message]}
                    else:
                        # 初始状态
                        inputs = {**initial_state, "messages": [user_message]}
                except Exception:
                    # 如果没有状态，使用初始状态
                    inputs = {**initial_state, "messages": [user_message]}

                # 执行图
                safe_print("机器人：", end="", flush=True)
                has_printed_response = False
                for event in graph.stream(inputs, config, stream_mode="values"):
                    if "messages" in event and event["messages"]:
                        latest_message = event["messages"][-1]
                        if isinstance(latest_message, AIMessage) and not has_printed_response:
                            safe_print(latest_message.content, end="", flush=True)
                            has_printed_response = True
                safe_print("")  # 换行

            except KeyboardInterrupt:
                safe_print("\n\n程序被中断。")
                break
            except Exception as e:
                safe_print(f"\n发生错误：{e}")
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()