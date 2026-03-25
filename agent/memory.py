import os
import json
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from models.schemas import UserMemory, UserProfile
from agent.llm import llm_config


class MemoryManager:
    def __init__(self, memory_storage_path: str = "./agent/memory"):
        self.memory_storage_path = memory_storage_path
        os.makedirs(self.memory_storage_path, exist_ok=True)
        self.llm = llm_config.get_llm()
    
    def _get_user_memory_file(self, user_id: str) -> str:
        """获取用户记忆文件路径"""
        return os.path.join(self.memory_storage_path, f"{user_id}.json")
    
    def load_user_memory(self, user_id: str) -> UserMemory:
        """加载用户记忆"""
        file_path = self._get_user_memory_file(user_id)
        
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return UserMemory(**data)
            except Exception as e:
                print(f"Error loading user memory: {e}")
        
        # 如果文件不存在，返回空记忆
        return UserMemory(
            user_id=user_id,
            profile=None,
            exercise_history=[],
            conversation_history=[],
            body_data_changes=[],
            preferences=[],
            last_updated=datetime.now().isoformat()
        )
    
    def save_user_memory(self, memory: UserMemory):
        """保存用户记忆"""
        file_path = self._get_user_memory_file(memory.user_id)
        
        try:
            memory.last_updated = datetime.now().isoformat()
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(memory.model_dump(), f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving user memory: {e}")
    
    def update_user_profile(self, user_id: str, profile: UserProfile):
        """更新用户画像"""
        memory = self.load_user_memory(user_id)
        memory.profile = profile
        self.save_user_memory(memory)
    
    def add_exercise_record(self, user_id: str, exercise_data: Dict[str, Any]):
        """添加锻炼记录"""
        memory = self.load_user_memory(user_id)
        memory.exercise_history.append({
            **exercise_data,
            "timestamp": datetime.now().isoformat()
        })
        # 记忆分层管理
        self._manage_memory_layers(memory)
        self.save_user_memory(memory)
    
    def add_conversation(self, user_id: str, user_message: str, agent_response: str):
        """添加对话记录"""
        memory = self.load_user_memory(user_id)
        memory.conversation_history.append({
            "user": user_message,
            "agent": agent_response,
            "timestamp": datetime.now().isoformat()
        })
        # 记忆分层管理
        self._manage_memory_layers(memory)
        self.save_user_memory(memory)
    
    def _manage_memory_layers(self, memory: UserMemory):
        """管理记忆分层"""
        # 短期记忆：最近 24 小时
        short_term_cutoff = (datetime.now() - timedelta(hours=24)).isoformat()
        
        # 中期记忆：最近 7 天
        medium_term_cutoff = (datetime.now() - timedelta(days=7)).isoformat()
        
        # 长期记忆：超过 7 天
        
        # 对话记忆管理
        if len(memory.conversation_history) > 50:
            # 对超过 7 天的对话进行总结
            recent_conversations = []
            old_conversations = []
            
            for conv in memory.conversation_history:
                if conv["timestamp"] > medium_term_cutoff:
                    recent_conversations.append(conv)
                else:
                    old_conversations.append(conv)
            
            # 对旧对话进行总结
            if old_conversations:
                summary = self._summarize_conversations(old_conversations)
                # 保留总结而不是详细对话
                memory.conversation_history = recent_conversations
                # 添加总结记录
                memory.conversation_history.append({
                    "user": "系统总结",
                    "agent": summary,
                    "timestamp": datetime.now().isoformat(),
                    "is_summary": True
                })
        
        # 锻炼记录管理
        if len(memory.exercise_history) > 100:
            # 保留最近 50 条详细记录，对更早的记录进行总结
            recent_exercises = memory.exercise_history[-50:]
            old_exercises = memory.exercise_history[:-50]
            
            if old_exercises:
                summary = self._summarize_exercises(old_exercises)
                # 保留最近的详细记录
                memory.exercise_history = recent_exercises
                # 添加总结记录
                memory.exercise_history.insert(0, {
                    "type": "summary",
                    "content": summary,
                    "timestamp": old_exercises[0]["timestamp"],
                    "is_summary": True
                })
    
    def _summarize_conversations(self, conversations: List[Dict[str, Any]]) -> str:
        """总结对话记录"""
        try:
            conversation_text = "\n".join([f"用户: {conv['user']}\n助手: {conv['agent']}" for conv in conversations])
            prompt = f"请总结以下对话，保留关键信息：\n{conversation_text}"
            summary = self.llm.invoke(prompt)
            return summary
        except Exception as e:
            print(f"Error summarizing conversations: {e}")
            return "对话总结"
    
    def _summarize_exercises(self, exercises: List[Dict[str, Any]]) -> str:
        """总结锻炼记录"""
        try:
            exercise_text = "\n".join([f"{ex['exercise_type']}: {ex['count']}次，得分{ex['score']}" for ex in exercises if 'exercise_type' in ex])
            prompt = f"请总结以下锻炼记录，保留关键信息：\n{exercise_text}"
            summary = self.llm.invoke(prompt)
            return summary
        except Exception as e:
            print(f"Error summarizing exercises: {e}")
            return "锻炼总结"
    
    def get_recent_exercise_history(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """获取最近的锻炼历史"""
        memory = self.load_user_memory(user_id)
        # 过滤掉总结记录，只返回详细记录
        detailed_exercises = [ex for ex in memory.exercise_history if not ex.get('is_summary', False)]
        return detailed_exercises[-limit:]
    
    def get_user_profile(self, user_id: str) -> Optional[UserProfile]:
        """获取用户画像"""
        memory = self.load_user_memory(user_id)
        return memory.profile
    
    def get_relevant_memory(self, user_id: str, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """获取与查询相关的记忆"""
        memory = self.load_user_memory(user_id)
        relevant_memory = []
        
        # 搜索对话历史
        for conv in memory.conversation_history:
            if not conv.get('is_summary', False) and (query.lower() in conv['user'].lower() or query.lower() in conv['agent'].lower()):
                relevant_memory.append({
                    "type": "conversation",
                    "content": f"用户: {conv['user']}\n助手: {conv['agent']}",
                    "timestamp": conv['timestamp']
                })
        
        # 搜索锻炼记录
        for ex in memory.exercise_history:
            if not ex.get('is_summary', False) and 'exercise_type' in ex and query.lower() in ex['exercise_type'].lower():
                relevant_memory.append({
                    "type": "exercise",
                    "content": f"{ex['exercise_type']}: {ex['count']}次，得分{ex['score']}",
                    "timestamp": ex['timestamp']
                })
        
        # 按时间排序，返回最近的记录
        relevant_memory.sort(key=lambda x: x['timestamp'], reverse=True)
        return relevant_memory[:limit]


# 全局实例
memory_manager = MemoryManager()
