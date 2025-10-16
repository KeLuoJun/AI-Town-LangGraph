# 赛博小镇 - 项目使用说明

## 📋 项目概述

赛博小镇是一个基于LangGraph框架的AI NPC对话系统，展示了现代多智能体系统在游戏场景中的应用。项目通过FastAPI后端和Godot前端，实现了具有记忆、情感和自主行为的AI角色。

## 🏗️ 系统架构

```
赛博小镇
├── backend/           # Python后端服务
│   ├── agents.py      # NPC智能体管理 (LangGraph)
│   ├── batch_generator.py  # 批量对话生成
│   ├── relationship_manager.py  # 好感度管理
│   ├── main.py        # FastAPI服务入口
│   └── ...
├── frontend/          # Godot游戏客户端
└── docs/             # 文档目录
```

## 🚀 核心技术详解

### 1. LangGraph多智能体系统

**技术特点:**
- 使用`create_react_agent`创建响应式智能体
- 支持工具调用和状态管理
- 内置记忆检查点机制

**实现细节:**
```python
# 创建NPC智能体
agent = create_react_agent(
    model=self.llm,
    tools=[],  # 可扩展工具集
    prompt=system_prompt,  # 角色系统提示
    checkpointer=MemorySaver()  # 记忆检查点
)
```

### 2. 自定义记忆管理系统

**双层记忆架构:**
- **工作记忆**: 存储最近10条对话，用于短期上下文
- **情节记忆**: 存储重要对话历史，支持长期记忆检索

**技术实现:**
```python
class MemoryManager:
    def __init__(self, npc_name: str, storage_path: str):
        self.working_memory: List[MemoryItem] = []  # 工作记忆
        self.episodic_memory: List[MemoryItem] = []  # 情节记忆
        self.working_memory_capacity = 10
        self.episodic_memory_capacity = 100
```

### 3. 多LLM提供商支持

**支持的LLM服务:**
- OpenAI GPT系列 (gpt-4o-mini等)
- Anthropic Claude系列 (claude-3-haiku等)
- 自定义LLM服务 (通过OpenAI兼容接口)

**配置优先级:**
1. 自定义LLM配置 (.env中的LLM_API_KEY)
2. OpenAI GPT (OPENAI_API_KEY)
3. Anthropic Claude (ANTHROPIC_API_KEY)

### 4. 批量对话生成系统

**优化策略:**
- 一次LLM调用生成所有NPC对话
- 降低API调用成本和延迟
- 支持场景上下文感知

**实现机制:**
```python
def generate_batch_dialogues(self, context: Optional[str] = None) -> Dict[str, str]:
    # 构建批量提示词
    prompt = self._build_batch_prompt(context)
    # 单次LLM调用
    response = self.llm.invoke([HumanMessage(content=prompt)])
    # 解析JSON响应
    return self._parse_response(response.content)
```

### 5. 实时好感度系统

**情感分析维度:**
- 玩家态度 (友好/中立/不友好)
- 对话内容 (积极/中立/消极)
- 互动质量 (深入/一般/敷衍)
- 情感倾向 (赞美/批评/中性)

**好感度变化规则:**
- 赞美、感谢: +3 到 +8
- 友好交流: +1 到 +3
- 普通闲聊: 0
- 批评质疑: -3 到 -8
- 侮辱攻击: -8 到 -15

## ⚙️ 环境配置

### 1. 基础环境要求

```bash
Python 3.10+
Node.js 16+ (可选，用于前端开发)
Godot 4.x (游戏客户端)
```

### 2. 依赖安装

```bash
cd backend
pip install -r requirements.txt
```

**核心依赖:**
```
fastapi>=0.104.1
uvicorn>=0.24.0
langgraph>=0.2.0
langchain>=0.3.0
langchain-openai>=0.2.0
langchain-anthropic>=0.2.0
```

### 3. 环境变量配置

创建 `backend/.env` 文件:

```env
# 自定义LLM配置 (推荐)
LLM_MODEL_ID=qwen3-max
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 或使用OpenAI
# OPENAI_API_KEY=your_openai_key

# 或使用Anthropic
# ANTHROPIC_API_KEY=your_anthropic_key
```

## 🎮 使用指南

### 1. 启动后端服务

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. API接口说明

**核心接口:**
- `POST /chat/{npc_name}` - 与指定NPC对话
- `GET /npcs` - 获取所有NPC信息
- `GET /npcs/{npc_name}/affinity` - 查询好感度
- `GET /npcs/{npc_name}/memories` - 查询记忆
- `POST /batch/generate` - 批量生成对话

**对话接口示例:**
```bash
curl -X POST "http://localhost:8000/chat/张三" \
  -H "Content-Type: application/json" \
  -d '{"message": "你好，最近在做什么项目？", "player_id": "player"}'
```

### 3. 启动游戏客户端

1. 使用Godot 4.x打开 `frontend/` 目录
2. 配置后端服务地址 (默认: http://localhost:8000)
3. 运行游戏场景

## 🔧 自定义配置

### 1. 添加新的NPC角色

在 `agents.py` 中的 `NPC_ROLES` 字典添加新角色:

```python
NPC_ROLES = {
    "新角色": {
        "title": "职业",
        "location": "位置",
        "activity": "活动",
        "personality": "性格特点",
        "expertise": "专业领域",
        "style": "对话风格",
        "hobbies": "兴趣爱好"
    }
}
```

### 2. 调整记忆容量

修改 `MemoryManager` 的容量参数:

```python
self.working_memory_capacity = 20  # 工作记忆容量
self.episodic_memory_capacity = 200  # 情节记忆容量
```

### 3. 自定义LLM参数

在 `get_llm_instance()` 函数中调整:

```python
ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,  # 创造性 (0-1)
    max_tokens=1000,  # 最大输出长度
    timeout=30        # 超时时间(秒)
)
```

## 📊 性能优化

### 1. 批量对话生成
- 使用 `NPCBatchGenerator` 一次性生成所有NPC对话
- 减少API调用次数，降低成本

### 2. 记忆管理优化
- 工作记忆限制容量，避免上下文过长
- 情节记忆按重要性排序，保留关键信息

### 3. 超时和错误处理
- 所有LLM调用设置30秒超时
- 失败时自动降级到预设对话

## 🐛 常见问题

### Q: LLM调用超时怎么办？
A: 检查网络连接和API密钥，系统会自动使用预设对话作为备选。

### Q: 如何切换不同的LLM提供商？
A: 修改 `.env` 文件中的API密钥配置，系统会按优先级自动选择。

### Q: 记忆文件存储在哪里？
A: 存储在 `backend/data/memories/{npc_name}/` 目录下。

### Q: 如何重置NPC记忆？
A: 调用 `/npcs/{npc_name}/clear_memory` 接口或删除对应的记忆文件。

## 📈 扩展开发

### 1. 添加新工具
为NPC智能体添加工具调用能力:

```python
@tool
def search_knowledge(query: str) -> str:
    """搜索知识库"""
    return "搜索结果..."

# 在create_react_agent中添加tools参数
agent = create_react_agent(model=llm, tools=[search_knowledge], ...)
```

### 2. 集成向量数据库
为记忆系统添加语义搜索:

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# 创建向量存储
vectorstore = Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory="./chroma_db"
)
```

### 3. 多玩家支持
扩展系统支持多个玩家:

```python
# 在记忆和好感度系统中使用player_id区分不同玩家
def get_affinity(self, npc_name: str, player_id: str) -> float:
    return self.affinity_scores.get(npc_name, {}).get(player_id, 50.0)
```

## 📝 开发日志

- **v2.0**: 从HelloAgents迁移到LangGraph，支持多LLM提供商
- **v1.0**: 基于HelloAgents的初始版本

## 🤝 贡献指南

1. Fork项目仓库
2. 创建功能分支
3. 提交代码变更
4. 发起Pull Request

## 📞 技术支持

如有问题，请查看项目文档或提交Issue。

---

*本项目基于LangGraph框架，展示了现代多智能体系统的最佳实践。*