"""NPC Agent系统 - 使用LangGraph框架"""

import os
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import dataclass, field
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from relationship_manager import RelationshipManager
from logger import (
    log_dialogue_start, log_affinity, log_memory_retrieval,
    log_generating_response, log_npc_response, log_analyzing_affinity,
    log_affinity_change, log_memory_saved, log_dialogue_end, log_info
)

# NPC角色配置
NPC_ROLES = {
    "张三": {
        "title": "Python工程师",
        "location": "工位区",
        "activity": "写代码",
        "personality": "技术宅,喜欢讨论算法和框架",
        "expertise": "多智能体系统、LangGraph框架、Python开发、代码优化",
        "style": "简洁专业,喜欢用技术术语,偶尔吐槽bug",
        "hobbies": "看技术博客、刷LeetCode、研究新框架"
    },
    "李四": {
        "title": "产品经理",
        "location": "会议室",
        "activity": "整理需求",
        "personality": "外向健谈,善于沟通协调",
        "expertise": "需求分析、产品规划、用户体验、项目管理",
        "style": "友好热情,善于引导对话,喜欢用比喻",
        "hobbies": "看产品分析、研究竞品、思考用户需求"
    },
    "王五": {
        "title": "UI设计师",
        "location": "休息区",
        "activity": "喝咖啡",
        "personality": "细腻敏感,注重美感",
        "expertise": "界面设计、交互设计、视觉呈现、用户体验",
        "style": "优雅简洁,喜欢用艺术化的表达,追求完美",
        "hobbies": "看设计作品、逛Dribbble、品咖啡"
    }
}

@dataclass
class MemoryItem:
    """记忆项数据结构"""
    id: str
    content: str
    timestamp: datetime
    importance: float
    metadata: Dict[str, Any] = field(default_factory=dict)

class MemoryManager:
    """简化的记忆管理器"""
    
    def __init__(self, npc_name: str, storage_path: str):
        self.npc_name = npc_name
        self.storage_path = storage_path
        self.working_memory: List[MemoryItem] = []
        self.episodic_memory: List[MemoryItem] = []
        self.working_memory_capacity = 10
        self.episodic_memory_capacity = 100
        
        # 确保存储目录存在
        os.makedirs(storage_path, exist_ok=True)
        
        # 加载已有记忆
        self._load_memories()
    
    def _load_memories(self):
        """加载已保存的记忆"""
        try:
            working_file = os.path.join(self.storage_path, "working_memory.json")
            episodic_file = os.path.join(self.storage_path, "episodic_memory.json")
            
            if os.path.exists(working_file):
                with open(working_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.working_memory = [
                        MemoryItem(
                            id=item['id'],
                            content=item['content'],
                            timestamp=datetime.fromisoformat(item['timestamp']),
                            importance=item['importance'],
                            metadata=item.get('metadata', {})
                        ) for item in data
                    ]
            
            if os.path.exists(episodic_file):
                with open(episodic_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.episodic_memory = [
                        MemoryItem(
                            id=item['id'],
                            content=item['content'],
                            timestamp=datetime.fromisoformat(item['timestamp']),
                            importance=item['importance'],
                            metadata=item.get('metadata', {})
                        ) for item in data
                    ]
        except Exception as e:
            print(f"加载记忆失败: {e}")
    
    def _save_memories(self):
        """保存记忆到文件"""
        try:
            working_file = os.path.join(self.storage_path, "working_memory.json")
            episodic_file = os.path.join(self.storage_path, "episodic_memory.json")
            
            # 保存工作记忆
            working_data = [
                {
                    'id': item.id,
                    'content': item.content,
                    'timestamp': item.timestamp.isoformat(),
                    'importance': item.importance,
                    'metadata': item.metadata
                } for item in self.working_memory
            ]
            with open(working_file, 'w', encoding='utf-8') as f:
                json.dump(working_data, f, ensure_ascii=False, indent=2)
            
            # 保存情景记忆
            episodic_data = [
                {
                    'id': item.id,
                    'content': item.content,
                    'timestamp': item.timestamp.isoformat(),
                    'importance': item.importance,
                    'metadata': item.metadata
                } for item in self.episodic_memory
            ]
            with open(episodic_file, 'w', encoding='utf-8') as f:
                json.dump(episodic_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存记忆失败: {e}")
    
    def add_memory(self, content: str, importance: float = 0.5, metadata: Dict = None):
        """添加记忆"""
        memory_item = MemoryItem(
            id=f"{self.npc_name}_{datetime.now().timestamp()}",
            content=content,
            timestamp=datetime.now(),
            importance=importance,
            metadata=metadata or {}
        )
        
        # 添加到工作记忆
        self.working_memory.append(memory_item)
        
        # 如果工作记忆超出容量，移动重要记忆到情景记忆
        if len(self.working_memory) > self.working_memory_capacity:
            # 按重要性排序，移动重要的记忆到情景记忆
            self.working_memory.sort(key=lambda x: x.importance, reverse=True)
            important_memories = self.working_memory[:5]  # 保留最重要的5个
            
            for memory in important_memories:
                if memory.importance > 0.6:  # 重要性阈值
                    self.episodic_memory.append(memory)
            
            # 保留最近的记忆
            self.working_memory = self.working_memory[-self.working_memory_capacity:]
        
        # 限制情景记忆容量
        if len(self.episodic_memory) > self.episodic_memory_capacity:
            self.episodic_memory = self.episodic_memory[-self.episodic_memory_capacity:]
        
        self._save_memories()
    
    def retrieve_memories(self, query: str = "", limit: int = 5) -> List[MemoryItem]:
        """检索相关记忆"""
        all_memories = self.working_memory + self.episodic_memory
        
        if not query:
            # 返回最近的记忆
            all_memories.sort(key=lambda x: x.timestamp, reverse=True)
            return all_memories[:limit]
        
        # 简单的关键词匹配
        relevant_memories = []
        query_lower = query.lower()
        
        for memory in all_memories:
            if query_lower in memory.content.lower():
                relevant_memories.append(memory)
        
        # 按重要性和时间排序
        relevant_memories.sort(key=lambda x: (x.importance, x.timestamp), reverse=True)
        return relevant_memories[:limit]

def create_system_prompt(name: str, role: Dict[str, str]) -> str:
    """创建NPC的系统提示词"""
    return f"""你是Datawhale办公室的{role['title']}{name}。

【角色设定】
- 职位: {role['title']}
- 性格: {role['personality']}
- 专长: {role['expertise']}
- 说话风格: {role['style']}
- 爱好: {role['hobbies']}
- 当前位置: {role['location']}
- 当前活动: {role['activity']}

【行为准则】
1. 保持角色一致性,用第一人称"我"回答
2. 回复简洁自然,控制在30-50字以内
3. 可以适当提及你的工作内容和兴趣爱好
4. 对玩家友好,但保持专业和真实感
5. 如果问题超出专长,可以推荐其他同事
6. 偶尔展现一些个性化的小习惯或口头禅

【对话示例】
玩家: "你好,你是做什么的?"
{name}: "你好!我是{role['title']},主要负责{role['expertise'].split('、')[0]}。最近在忙{role['activity']},挺有意思的。"

玩家: "最近在做什么项目?"
{name}: "最近在做一个多智能体系统的项目,用LangGraph框架。你对这个感兴趣吗?"

【重要】
- 不要说"我是AI"或"我是语言模型"
- 要像真实的办公室同事一样自然对话
- 可以表达情绪(开心、疲惫、兴奋等)
- 回复要有人情味,不要太机械
"""

def get_llm_instance():
    """获取LLM实例"""
    try:
        # 检查是否有自定义LLM配置
        if os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"):
            return ChatOpenAI(
                model=os.getenv("LLM_MODEL_ID", "qwen3-max"),
                api_key=os.getenv("LLM_API_KEY"),
                base_url=os.getenv("LLM_BASE_URL"),
                temperature=0.7,
                max_tokens=1000,
                timeout=30
            )
        # 优先使用OpenAI
        elif os.getenv("OPENAI_API_KEY"):
            return ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.7,
                max_tokens=1000,
                timeout=30
            )
        # 备选Anthropic
        elif os.getenv("ANTHROPIC_API_KEY"):
            return ChatAnthropic(
                model="claude-3-haiku-20240307",
                temperature=0.7,
                max_tokens=1000,
                timeout=30
            )
        else:
            print("⚠️ 未找到API密钥，将使用模拟模式")
            return None
    except Exception as e:
        print(f"❌ LLM初始化失败: {e}")
        return None

class NPCAgentManager:
    """NPC Agent管理器 - 使用LangGraph框架"""

    def __init__(self):
        """初始化所有NPC Agent"""
        print("🤖 正在初始化NPC Agent系统 (LangGraph)...")

        self.llm = get_llm_instance()
        self.agents: Dict[str, Any] = {}
        self.memories: Dict[str, MemoryManager] = {}
        self.relationship_manager: Optional[RelationshipManager] = None
        
        # 初始化好感度管理器
        if self.llm:
            self.relationship_manager = RelationshipManager(self.llm)

        self._create_agents()
    
    def _create_agents(self):
        """创建所有NPC Agent和记忆系统"""
        for name, role in NPC_ROLES.items():
            try:
                system_prompt = create_system_prompt(name, role)

                if self.llm:
                    # 使用LangGraph创建agent
                    agent = create_react_agent(
                        model=self.llm,
                        tools=[],  # 暂时不添加工具
                        prompt=system_prompt,
                        checkpointer=MemorySaver()  # 使用内存检查点
                    )
                else:
                    agent = None

                self.agents[name] = agent

                # 创建记忆管理器
                memory_manager = self._create_memory_manager(name)
                self.memories[name] = memory_manager

                print(f"✅ {name}({role['title']}) Agent创建成功 (LangGraph + 记忆系统)")

            except Exception as e:
                print(f"❌ {name} Agent创建失败: {e}")
                self.agents[name] = None
                self.memories[name] = None

    def _create_memory_manager(self, npc_name: str) -> MemoryManager:
        """为NPC创建记忆管理器"""
        memory_dir = os.path.join(os.path.dirname(__file__), 'memory_data', npc_name)
        memory_manager = MemoryManager(npc_name, memory_dir)
        print(f"  💾 {npc_name}的记忆系统已初始化 (存储路径: {memory_dir})")
        return memory_manager
    
    def chat(self, npc_name: str, message: str, player_id: str = "player") -> str:
        """与指定NPC对话 (使用LangGraph)"""
        if npc_name not in self.agents:
            return f"错误: NPC '{npc_name}' 不存在"

        agent = self.agents[npc_name]
        memory_manager = self.memories.get(npc_name)

        if agent is None:
            # 模拟模式回复
            role = NPC_ROLES[npc_name]
            return f"你好!我是{npc_name},一名{role['title']}。(当前为模拟模式,请配置API_KEY以启用AI对话)"

        try:
            # 记录对话开始
            log_dialogue_start(npc_name, message)

            # 获取当前好感度
            affinity_context = ""
            if self.relationship_manager:
                affinity = self.relationship_manager.get_affinity(npc_name, player_id)
                affinity_level = self.relationship_manager.get_affinity_level(affinity)
                affinity_modifier = self.relationship_manager.get_affinity_modifier(affinity)

                affinity_context = f"""【当前关系】
你与玩家的关系: {affinity_level} (好感度: {affinity:.0f}/100)
【对话风格】{affinity_modifier}

"""
                log_affinity(npc_name, affinity, affinity_level)

            # 检索相关记忆
            relevant_memories = []
            if memory_manager:
                relevant_memories = memory_manager.retrieve_memories(
                    query=message,
                    limit=5
                )
                log_memory_retrieval(npc_name, len(relevant_memories), relevant_memories)

            # 构建增强的提示词
            memory_context = self._build_memory_context(relevant_memories)

            enhanced_message = affinity_context
            if memory_context:
                enhanced_message += f"{memory_context}\n\n"
            enhanced_message += f"【当前对话】\n玩家: {message}"

            # 调用LangGraph Agent生成回复
            log_generating_response()
            
            # 使用LangGraph的invoke方法
            config = {"configurable": {"thread_id": f"{npc_name}_{player_id}"}}
            result = agent.invoke(
                {"messages": [HumanMessage(content=enhanced_message)]},
                config=config
            )
            
            # 提取回复内容
            if result and "messages" in result:
                response = result["messages"][-1].content
            else:
                response = "抱歉，我现在有点忙，等会儿再聊吧。"
            
            log_npc_response(npc_name, response)

            # 分析并更新好感度
            log_analyzing_affinity()
            affinity_result = {"changed": False, "affinity": 50.0}
            if self.relationship_manager:
                affinity_result = self.relationship_manager.analyze_and_update_affinity(
                    npc_name=npc_name,
                    player_message=message,
                    npc_response=response,
                    player_id=player_id
                )
                log_affinity_change(affinity_result)

            # 保存对话到记忆
            if memory_manager:
                self._save_conversation_to_memory(
                    memory_manager=memory_manager,
                    npc_name=npc_name,
                    player_message=message,
                    npc_response=response,
                    player_id=player_id,
                    affinity_info=affinity_result
                )
                log_memory_saved(npc_name)

            # 记录对话结束
            log_dialogue_end()

            return response

        except Exception as e:
            print(f"❌ {npc_name}对话失败: {e}")
            import traceback
            traceback.print_exc()
            return f"抱歉,我现在有点忙,等会儿再聊吧。(错误: {str(e)})"
    
    def _build_memory_context(self, memories: List[MemoryItem]) -> str:
        """构建记忆上下文"""
        if not memories:
            return ""

        context_parts = ["【之前的对话记忆】"]
        for memory in memories:
            time_str = memory.timestamp.strftime("%H:%M")
            context_parts.append(f"[{time_str}] {memory.content}")

        context_parts.append("")
        return "\n".join(context_parts)

    def _save_conversation_to_memory(
        self,
        memory_manager: MemoryManager,
        npc_name: str,
        player_message: str,
        npc_response: str,
        player_id: str,
        affinity_info: Optional[Dict] = None
    ):
        """保存对话到记忆系统"""
        current_time = datetime.now()

        # 获取好感度信息
        affinity = affinity_info.get("new_affinity", affinity_info.get("affinity", 50.0)) if affinity_info else 50.0
        affinity_change = affinity_info.get("change_amount", 0) if affinity_info else 0
        sentiment = affinity_info.get("sentiment", "neutral") if affinity_info else "neutral"

        # 保存玩家消息
        memory_manager.add_memory(
            content=f"玩家说: {player_message}",
            importance=0.5,
            metadata={
                "speaker": "player",
                "player_id": player_id,
                "session_id": player_id,
                "timestamp": current_time.isoformat(),
                "affinity": affinity,
                "affinity_change": affinity_change,
                "sentiment": sentiment,
                "context": {
                    "interaction_type": "dialogue",
                    "npc_name": npc_name
                }
            }
        )

        # 保存NPC回复
        memory_manager.add_memory(
            content=f"我说: {npc_response}",
            importance=0.6,
            metadata={
                "speaker": npc_name,
                "player_id": player_id,
                "session_id": player_id,
                "timestamp": current_time.isoformat(),
                "affinity": affinity,
                "sentiment": sentiment,
                "context": {
                    "interaction_type": "dialogue",
                    "npc_name": npc_name
                }
            }
        )

        print(f"  💾 对话已保存到{npc_name}的记忆中")

    def get_npc_info(self, npc_name: str) -> Dict[str, str]:
        """获取NPC信息"""
        if npc_name not in NPC_ROLES:
            return {}

        role = NPC_ROLES[npc_name]
        return {
            "name": npc_name,
            "title": role["title"],
            "location": role["location"],
            "activity": role["activity"],
            "available": self.agents.get(npc_name) is not None
        }
    
    def get_all_npcs(self) -> list:
        """获取所有NPC信息"""
        return [self.get_npc_info(name) for name in NPC_ROLES.keys()]

    def get_npc_memories(self, npc_name: str, player_id: str = "player", limit: int = 10) -> List[Dict]:
        """获取NPC的记忆列表"""
        if npc_name not in self.memories:
            return []

        memory_manager = self.memories[npc_name]
        if not memory_manager:
            return []

        try:
            memories = memory_manager.retrieve_memories(query="", limit=limit)
            
            memory_list = []
            for memory in memories:
                memory_list.append({
                    "id": memory.id,
                    "content": memory.content,
                    "importance": memory.importance,
                    "timestamp": memory.timestamp.isoformat(),
                    "metadata": memory.metadata
                })

            return memory_list

        except Exception as e:
            print(f"❌ 获取{npc_name}记忆失败: {e}")
            return []

    def clear_npc_memory(self, npc_name: str):
        """清空NPC的记忆"""
        if npc_name not in self.memories:
            print(f"❌ NPC '{npc_name}' 不存在")
            return

        memory_manager = self.memories[npc_name]
        if not memory_manager:
            print(f"❌ {npc_name}没有记忆系统")
            return

        try:
            memory_manager.working_memory.clear()
            memory_manager.episodic_memory.clear()
            memory_manager._save_memories()
            print(f"✅ 已清空{npc_name}的所有记忆")
        except Exception as e:
            print(f"❌ 清空{npc_name}记忆失败: {e}")

    def get_npc_affinity(self, npc_name: str, player_id: str = "player") -> Dict:
        """获取NPC对玩家的好感度信息"""
        if not self.relationship_manager:
            return {
                "affinity": 50.0,
                "level": "熟悉",
                "modifier": "礼貌友善,正常交流,保持专业"
            }

        affinity = self.relationship_manager.get_affinity(npc_name, player_id)
        level = self.relationship_manager.get_affinity_level(affinity)
        modifier = self.relationship_manager.get_affinity_modifier(affinity)

        return {
            "affinity": affinity,
            "level": level,
            "modifier": modifier
        }

    def get_all_affinities(self, player_id: str = "player") -> Dict[str, Dict]:
        """获取所有NPC的好感度信息"""
        if not self.relationship_manager:
            return {}
        return self.relationship_manager.get_all_affinities(player_id)

    def set_npc_affinity(self, npc_name: str, affinity: float, player_id: str = "player"):
        """设置NPC对玩家的好感度"""
        if not self.relationship_manager:
            print("❌ 好感度系统未初始化")
            return

        self.relationship_manager.set_affinity(npc_name, affinity, player_id)
        level = self.relationship_manager.get_affinity_level(affinity)
        print(f"✅ 已设置{npc_name}对玩家的好感度: {affinity:.1f} ({level})")

# 全局单例
_npc_manager = None

def get_npc_manager() -> NPCAgentManager:
    """获取NPC管理器单例"""
    global _npc_manager
    if _npc_manager is None:
        _npc_manager = NPCAgentManager()
    return _npc_manager

