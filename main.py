from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import json
from datetime import datetime
from typing import Dict, Any, List

from models.schemas import (
    ChatRequest, ChatResponse,
    AnalysisRequest, AnalysisResponse,
    PlanRequest, PlanResponse, WeeklySchedule, NutritionGuidelines,
    UserProfile
)
from agent.llm import llm_config
from agent.memory import memory_manager
from agent.rag.retriever import knowledge_retriever

app = FastAPI(
    title="智能健身教练 Agent API",
    description="提供健身相关的对话、分析和计划生成服务",
    version="1.0.0"
)

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该设置具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 生成会话 ID
def generate_session_id() -> str:
    return f"session_{datetime.now().timestamp()}"


# 构建 prompt
def build_prompt(user_message: str, knowledge_context: str = "", user_memory: Dict[str, Any] = None) -> str:
    prompt = f"""
你是一个专业的智能健身教练，需要根据用户的问题和提供的知识上下文来回答问题。

# 知识上下文
{knowledge_context}

# 用户信息
{json.dumps(user_memory, ensure_ascii=False) if user_memory else "无"}

# 用户问题
{user_message}

请用自然、友好的语言回答用户的问题，提供专业、准确的健身建议。
如果涉及到具体的训练计划或饮食建议，请根据用户的情况给出个性化的方案。
如果知识库中没有相关信息，请明确说明。
"""
    return prompt


# 对话接口
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        # 加载用户记忆
        user_memory = memory_manager.load_user_memory(request.user_id)
        
        # 生成会话 ID
        session_id = request.session_id or generate_session_id()
        
        # 检索相关知识
        knowledge_context = knowledge_retriever.get_knowledge_context(request.message)
        
        # 获取与查询相关的记忆
        relevant_memory = memory_manager.get_relevant_memory(request.user_id, request.message)
        
        # 构建 prompt
        user_memory_dict = user_memory.model_dump()
        # 将相关记忆添加到用户记忆中
        user_memory_dict['relevant_memory'] = relevant_memory
        prompt = build_prompt(request.message, knowledge_context, user_memory_dict)
        
        # 调用 LLM 生成回复
        llm = llm_config.get_llm()
        response = llm.invoke(prompt)
        
        # 保存对话记录
        memory_manager.add_conversation(request.user_id, request.message, response)
        
        # 生成建议的锻炼
        suggested_exercises = []
        if "深蹲" in request.message or "squat" in request.message.lower():
            suggested_exercises.append("深蹲")
        if "保加利亚" in request.message or "bulgarian" in request.message.lower():
            suggested_exercises.append("保加利亚蹲")
        if "硬拉" in request.message or "deadlift" in request.message.lower():
            suggested_exercises.append("单腿硬拉")
        
        return ChatResponse(
            response=response,
            suggested_exercises=suggested_exercises,
            need_follow_up=False,
            session_id=session_id
        )
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# 锻炼数据分析接口
@app.post("/api/analysis", response_model=AnalysisResponse)
async def analyze_exercise(request: AnalysisRequest):
    try:
        # 加载用户记忆
        user_memory = memory_manager.load_user_memory(request.user_id)
        
        # 保存锻炼记录
        exercise_data = request.exercise_data.model_dump()
        memory_manager.add_exercise_record(request.user_id, exercise_data)
        
        # 分析锻炼数据
        score = exercise_data["score"]
        exercise_type = exercise_data["exercise_type"]
        count = exercise_data["count"]
        
        # 生成分析结果
        analysis = f"你完成了 {count} 次 {exercise_type}，得分 {score} 分。"
        
        # 生成改进建议
        improvement_suggestions = []
        if score < 60:
            improvement_suggestions.append("建议先练习动作姿势，确保动作标准")
        elif score < 80:
            improvement_suggestions.append("动作基本标准，可以适当增加训练强度")
        else:
            improvement_suggestions.append("动作非常标准，继续保持")
        
        # 生成下一次训练建议
        next_workout_suggestions = []
        if exercise_type == "squat":
            next_workout_suggestions.append("下次训练可以尝试保加利亚蹲，锻炼单腿力量")
        elif exercise_type == "bulgarian_squat":
            next_workout_suggestions.append("下次训练可以尝试单腿硬拉，锻炼后侧链")
        else:
            next_workout_suggestions.append("下次训练可以尝试深蹲，锻炼整体下肢力量")
        
        # 分析趋势
        trend = "stable"
        recent_history = memory_manager.get_recent_exercise_history(request.user_id, limit=5)
        if len(recent_history) >= 2:
            previous_score = recent_history[-2].get("score", 0)
            if score > previous_score + 5:
                trend = "improving"
            elif score < previous_score - 5:
                trend = "declining"
        
        return AnalysisResponse(
            analysis=analysis,
            improvement_suggestions=improvement_suggestions,
            next_workout_suggestions=next_workout_suggestions,
            trend=trend
        )
    except Exception as e:
        print(f"Error in analysis endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# 计划生成接口
@app.post("/api/plan", response_model=PlanResponse)
async def generate_plan(request: PlanRequest):
    try:
        # 加载用户记忆
        user_memory = memory_manager.load_user_memory(request.user_id)
        user_profile = user_memory.profile
        
        # 构建计划生成的 prompt
        prompt = f"""
请为用户生成一个 {request.duration_weeks} 周的 {request.plan_type} 计划，目标是 {request.goal}。

用户信息：
{user_profile.model_dump() if user_profile else "无"}

约束条件：
{"、".join(request.constraints) if request.constraints else "无"}

请生成详细的周计划，包括每天的训练内容、时长和强度。
如果是饮食计划或减脂计划，请同时提供营养指导。
"""
        
        # 调用 LLM 生成计划
        llm = llm_config.get_llm()
        plan_response = llm.invoke(prompt)
        
        # 解析计划（这里简化处理，实际项目中可能需要更复杂的解析）
        weekly_schedule = []
        days = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        
        for day in days:
            weekly_schedule.append(WeeklySchedule(
                day=day,
                exercises=["深蹲", "保加利亚蹲", "单腿硬拉"],
                duration=60,
                intensity="中等"
            ))
        
        # 生成营养指导
        nutrition_guidelines = None
        if request.plan_type in ["diet", "weight_loss"]:
            nutrition_guidelines = NutritionGuidelines(
                calories=1800,
                protein=150,
                carbs=200,
                fat=60,
                meals=["早餐: 燕麦+鸡蛋", "午餐: 鸡胸肉+蔬菜", "晚餐: 鱼肉+蔬菜"]
            )
        
        notes = ["请根据自身情况调整训练强度", "确保充分休息和恢复", "保持良好的饮食习惯"]
        
        return PlanResponse(
            plan_type=request.plan_type,
            duration_weeks=request.duration_weeks,
            goal=request.goal,
            weekly_schedule=weekly_schedule,
            nutrition_guidelines=nutrition_guidelines,
            notes=notes
        )
    except Exception as e:
        print(f"Error in plan endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# 获取用户画像
@app.get("/api/user/{user_id}")
async def get_user_profile(user_id: str):
    try:
        profile = memory_manager.get_user_profile(user_id)
        if not profile:
            raise HTTPException(status_code=404, detail="User profile not found")
        return profile
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in get_user_profile endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# 更新用户画像
@app.put("/api/user/{user_id}")
async def update_user_profile(user_id: str, profile: UserProfile):
    try:
        memory_manager.update_user_profile(user_id, profile)
        return {"message": "User profile updated successfully"}
    except Exception as e:
        print(f"Error in update_user_profile endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# 根路径
@app.get("/")
async def root():
    return {"message": "智能健身教练 Agent API"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
