# 赛博小镇 - AI NPC对话系统

基于LangGraph框架的AI小镇模拟游戏,展示多智能体系统在游戏中的应用。

## 🎮 功能特性

- ✅ 3个AI NPC (张三、李四、王五)
- ✅ 智能对话系统 (基于LangGraph)
- ✅ 记忆系统 (短期+长期记忆)
- ✅ 好感度系统 (5个等级)
- ✅ NPC自主行为 (闲逛、工作)
- ✅ 批量对话生成系统
- ✅ 完整的日志系统

## 🛠️ 技术栈

- **游戏引擎:** Godot 4.x
- **后端框架:** FastAPI + Python 3.10+
- **AI框架:** LangGraph + LangChain
- **LLM支持:** OpenAI GPT、Anthropic Claude、自定义LLM服务
- **记忆管理:** 自定义MemoryManager
- **状态管理:** LangGraph StateGraph

## 🚀 核心技术

### LangGraph多智能体系统
- 使用`create_react_agent`创建响应式NPC智能体
- 自定义记忆管理器实现持久化记忆
- 支持工具调用和状态管理

### 智能对话系统
- 基于LangChain的统一LLM接口
- 支持多种LLM提供商 (OpenAI、Anthropic、自定义)
- 批量对话生成优化API调用成本

### 记忆与情感系统
- 工作记忆 + 情节记忆双层架构
- 实时好感度分析和管理
- 对话历史持久化存储

## 📦 快速开始

详见 [项目使用说明](USAGE_GUIDE.md)

## 📚 文档

- [项目使用说明](USAGE_GUIDE.md)
- [安装配置指南](SETUP_GUIDE.md)
- [对话日志系统](DIALOGUE_LOG_GUIDE.md)
- [好感度系统](AFFINITY_SYSTEM_GUIDE.md)
- [记忆系统](MEMORY_SYSTEM_GUIDE.md)

## 🔄 版本更新

### v2.0 (当前版本)
- ✅ 从HelloAgents迁移到LangGraph
- ✅ 支持多种LLM提供商
- ✅ 优化记忆管理系统
- ✅ 添加批量对话生成
- ✅ 改进错误处理和超时机制

### v1.0
- 基于HelloAgents的初始版本

## 📖 教程

本项目是《Hello-agents》教材第15章的配套案例，现已升级为LangGraph版本。

## 📄 许可证

CC BY-NC-SA 4.0
