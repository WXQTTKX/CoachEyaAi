from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


# 对话接口
class ChatRequest(BaseModel):
    user_id: str
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    suggested_exercises: List[str]
    need_follow_up: bool
    session_id: str


# 锻炼数据分析接口
class ExerciseData(BaseModel):
    exercise_type: str  # squat | bulgarian_squat | deadlift
    score: float
    count: int
    keypoints: Dict[str, Any]
    duration: int


class AnalysisRequest(BaseModel):
    user_id: str
    exercise_data: ExerciseData


class AnalysisResponse(BaseModel):
    analysis: str
    improvement_suggestions: List[str]
    next_workout_suggestions: List[str]
    trend: str  # improving | stable | declining


# 计划生成接口
class PlanRequest(BaseModel):
    user_id: str
    plan_type: str  # training | diet | weight_loss
    goal: str
    duration_weeks: int
    constraints: Optional[List[str]] = None


class WeeklySchedule(BaseModel):
    day: str
    exercises: List[str]
    duration: int
    intensity: str


class NutritionGuidelines(BaseModel):
    calories: int
    protein: int
    carbs: int
    fat: int
    meals: List[str]


class PlanResponse(BaseModel):
    plan_type: str
    duration_weeks: int
    goal: str
    weekly_schedule: List[WeeklySchedule]
    nutrition_guidelines: Optional[NutritionGuidelines] = None
    notes: List[str]


# 用户画像接口
class UserProfile(BaseModel):
    age: int
    gender: str  # male | female
    height_cm: float
    weight_kg: float
    fitness_goal: str
    experience_level: str  # beginner | intermediate | advanced
    preferences: List[str]


# 用户记忆结构
class UserMemory(BaseModel):
    user_id: str
    profile: Optional[UserProfile] = None
    exercise_history: List[Dict[str, Any]] = []
    conversation_history: List[Dict[str, Any]] = []
    body_data_changes: List[Dict[str, Any]] = []
    preferences: List[str] = []
    last_updated: str
