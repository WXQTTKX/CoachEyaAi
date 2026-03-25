# 智能健身教练 Agent API 接口文档

## 1. 项目概述

智能健身教练 Agent 是一个基于 FastAPI 和 LangChain 的后端服务，用于与 Java 后端系统集成，提供健身相关的对话、分析和计划生成服务。系统使用 RAG 技术增强 LLM 能力，并实现了智能记忆管理，为每个用户提供个性化的健身指导。

## 2. 技术栈

- **框架**：FastAPI
- **AI 编排**：LangChain
- **LLM**：通义千问（Qwen）
- **Embedding 模型**：通义千问向量模型
- **向量数据库**：Chroma
- **记忆存储**：JSON 文件（按用户 ID 分文件存储）

## 3. API 接口

### 3.1 对话接口

**路径**：`POST /api/chat`

**请求体**：
```json
{
  "user_id": "string",
  "message": "string",
  "session_id": "string (optional)"
}
```

**响应体**：
```json
{
  "response": "string",
  "suggested_exercises": ["string"],
  "need_follow_up": false,
  "session_id": "string"
}
```

**功能**：与用户进行自然语言对话，提供健身相关的建议和回答。系统会自动保存对话记录到用户记忆中。

### 3.2 锻炼数据分析接口

**路径**：`POST /api/analysis`

**请求体**：
```json
{
  "user_id": "string",
  "exercise_data": {
    "exercise_type": "squat | bulgarian_squat | deadlift",
    "score": 0.0,
    "count": 0,
    "keypoints": {},
    "duration": 0
  }
}
```

**响应体**：
```json
{
  "analysis": "string",
  "improvement_suggestions": ["string"],
  "next_workout_suggestions": ["string"],
  "trend": "improving | stable | declining"
}
```

**功能**：分析用户的锻炼数据，提供改进建议和下一次训练建议。系统会自动保存锻炼记录到用户记忆中。

### 3.3 计划生成接口

**路径**：`POST /api/plan`

**请求体**：
```json
{
  "user_id": "string",
  "plan_type": "training | diet | weight_loss",
  "goal": "string",
  "duration_weeks": 4,
  "constraints": ["string (optional)"]
}
```

**响应体**：
```json
{
  "plan_type": "string",
  "duration_weeks": 4,
  "goal": "string",
  "weekly_schedule": [],
  "nutrition_guidelines": {},
  "notes": ["string"]
}
```

**功能**：根据用户的目标和约束条件，生成个性化的训练计划、饮食计划或减脂计划。系统会参考用户的历史记录和偏好。

### 3.4 用户画像接口

**路径**：`GET /api/user/{user_id}`

**响应体**：
```json
{
  "age": 0,
  "gender": "male | female",
  "height_cm": 0.0,
  "weight_kg": 0.0,
  "fitness_goal": "string",
  "experience_level": "beginner | intermediate | advanced",
  "preferences": ["string"]
}
```

**功能**：获取用户的基本信息和健身目标。

**路径**：`PUT /api/user/{user_id}`

**请求体**：
```json
{
  "age": 0,
  "gender": "male | female",
  "height_cm": 0.0,
  "weight_kg": 0.0,
  "fitness_goal": "string",
  "experience_level": "beginner | intermediate | advanced",
  "preferences": ["string"]
}
```

**响应体**：
```json
{
  "message": "User profile updated successfully"
}
```

**功能**：更新用户的基本信息和健身目标。

## 4. 记忆管理机制

### 4.1 记忆存储方式

- **文件存储**：每个用户的记忆以独立的 JSON 文件存储，文件名格式为 `{user_id}.json`
- **存储路径**：默认存储在 `./agent/memory` 目录下
- **记忆结构**：包含用户基本信息、锻炼历史、对话历史、身体数据变化等

### 4.2 记忆分层管理

系统会自动对每个用户的记忆进行分层管理：
- **短期记忆**：最近 24 小时的详细记忆
- **中期记忆**：最近 7 天的重要记忆
- **长期记忆**：超过 7 天的总结记忆

### 4.3 记忆压缩与总结

系统会自动对长期记忆进行压缩和总结：
- 对超过 7 天的对话记录进行总结
- 对超过 50 条的锻炼记录进行总结
- 保留关键信息，减少存储量

## 5. Java 后端集成建议

### 5.1 用户 ID 管理

- 使用唯一的用户 ID 来标识每个用户
- 确保用户 ID 在整个系统中保持一致
- 建议使用系统中已有的用户 ID 体系

### 5.2 API 调用

使用 HTTP 客户端（如 OkHttp、RestTemplate）调用我们的 RESTful API，传递正确的 `user_id` 参数。

### 5.3 数据同步

- 当用户信息发生变化时，调用 `PUT /api/user/{user_id}` 更新
- 当用户完成锻炼后，调用 `POST /api/analysis` 保存锻炼记录
- 当用户与系统对话时，调用 `POST /api/chat` 保存对话记录

### 5.4 错误处理

- 处理 API 调用可能出现的错误
- 实现重试机制，确保数据能够正确保存
- 记录错误日志，便于排查问题

### 5.5 性能优化

- 批量处理锻炼记录，减少 API 调用次数
- 缓存用户信息，减少重复请求
- 合理安排 API 调用时机，避免高峰期集中请求

## 6. Java 代码示例

### 6.1 更新用户画像

```java
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

public class FitnessAgentClient {
    public static void main(String[] args) throws Exception {
        // 更新用户画像
        HttpClient client = HttpClient.newHttpClient();
        HttpRequest request = HttpRequest.newBuilder()
            .uri(URI.create("http://localhost:8000/api/user/user123"))
            .header("Content-Type", "application/json")
            .PUT(HttpRequest.BodyPublishers.ofString("{\n" +
                    "  \"age\": 25,\n" +
                    "  \"gender\": \"male\",\n" +
                    "  \"height_cm\": 175,\n" +
                    "  \"weight_kg\": 70,\n" +
                    "  \"fitness_goal\": \"增肌\",\n" +
                    "  \"experience_level\": \"intermediate\",\n" +
                    "  \"preferences\": [\"喜欢力量训练\", \"不喜欢有氧运动\"]\n" +
                    "}"))
            .build();
        HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
        System.out.println("更新用户画像响应: " + response.body());
    }
}
```

### 6.2 保存锻炼记录

```java
// 保存锻炼记录
HttpRequest analysisRequest = HttpRequest.newBuilder()
    .uri(URI.create("http://localhost:8000/api/analysis"))
    .header("Content-Type", "application/json")
    .POST(HttpRequest.BodyPublishers.ofString("{\n" +
            "  \"user_id\": \"user123\",\n" +
            "  \"exercise_data\": {\n" +
            "    \"exercise_type\": \"squat\",\n" +
            "    \"score\": 85.5,\n" +
            "    \"count\": 10,\n" +
            "    \"keypoints\": {},\n" +
            "    \"duration\": 60\n" +
            "  }\n" +
            "}"))
    .build();
HttpResponse<String> analysisResponse = client.send(analysisRequest, HttpResponse.BodyHandlers.ofString());
System.out.println("锻炼分析响应: " + analysisResponse.body());
```

### 6.3 与智能教练对话

```java
// 与智能教练对话
HttpRequest chatRequest = HttpRequest.newBuilder()
    .uri(URI.create("http://localhost:8000/api/chat"))
    .header("Content-Type", "application/json")
    .POST(HttpRequest.BodyPublishers.ofString("{\n" +
            "  \"user_id\": \"user123\",\n" +
            "  \"message\": \"如何正确做深蹲？\"\n" +
            "}"))
    .build();
HttpResponse<String> chatResponse = client.send(chatRequest, HttpResponse.BodyHandlers.ofString());
System.out.println("对话响应: " + chatResponse.body());
```

### 6.4 生成训练计划

```java
// 生成训练计划
HttpRequest planRequest = HttpRequest.newBuilder()
    .uri(URI.create("http://localhost:8000/api/plan"))
    .header("Content-Type", "application/json")
    .POST(HttpRequest.BodyPublishers.ofString("{\n" +
            "  \"user_id\": \"user123\",\n" +
            "  \"plan_type\": \"training\",\n" +
            "  \"goal\": \"增肌\",\n" +
            "  \"duration_weeks\": 4,\n" +
            "  \"constraints\": [\"每周只能训练3次\"]\n" +
            "}"))
    .build();
HttpResponse<String> planResponse = client.send(planRequest, HttpResponse.BodyHandlers.ofString());
System.out.println("计划生成响应: " + planResponse.body());
```

## 7. 环境配置

需要在 `.env` 文件中配置以下内容：

```text
# 通义千问 API 配置
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# LLM 模型配置（可选，默认 qwen-plus）
QWEN_MODEL_NAME=qwen-plus

# Embedding 模型配置（可选，默认 text-embedding-v1）
QWEN_EMBEDDING_MODEL=text-embedding-v1

# 知识库路径
KNOWLEDGE_BASE_PATH=./agent/knowledge

# 向量数据库路径
VECTOR_DB_PATH=./agent/rag/vector_db

# 记忆存储路径
MEMORY_STORAGE_PATH=./agent/memory
```

## 8. 部署步骤

1. **安装依赖**：`pip install -r requirements.txt`
2. **配置 `.env` 文件**：填写通义千问 API 密钥
3. **构建知识库**：`python build_knowledge_base.py`
4. **启动服务**：`python main.py`

## 9. 接口调用示例

### 9.1 对话接口

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "message": "如何正确做深蹲？"
  }'
```

### 9.2 锻炼数据分析接口

```bash
curl -X POST http://localhost:8000/api/analysis \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "exercise_data": {
      "exercise_type": "squat",
      "score": 85.5,
      "count": 10,
      "keypoints": {},
      "duration": 60
    }
  }'
```

### 9.3 计划生成接口

```bash
curl -X POST http://localhost:8000/api/plan \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "plan_type": "training",
    "goal": "增肌",
    "duration_weeks": 4,
    "constraints": ["每周只能训练3次"]
  }'
```

### 9.4 更新用户画像

```bash
curl -X PUT http://localhost:8000/api/user/user123 \
  -H "Content-Type: application/json" \
  -d '{
    "age": 25,
    "gender": "male",
    "height_cm": 175,
    "weight_kg": 70,
    "fitness_goal": "增肌",
    "experience_level": "intermediate",
    "preferences": ["喜欢力量训练", "不喜欢有氧运动"]
  }'
```

## 10. 最佳实践

### 10.1 用户 ID 管理

- 使用系统中已有的用户 ID 体系
- 确保用户 ID 的唯一性和一致性
- 避免频繁创建新的用户 ID

### 10.2 数据同步

- 实时同步用户信息和锻炼记录
- 批量处理大量锻炼数据
- 定期同步用户身体数据变化

### 10.3 错误处理

- 实现重试机制，处理网络错误
- 记录详细的错误日志
- 提供友好的错误提示给用户

### 10.4 性能优化

- 合理缓存用户信息
- 批量处理锻炼记录
- 避开系统高峰期进行大量数据同步

## 11. 常见问题解答

### 11.1 如何处理用户 ID 变更？

- 当用户 ID 变更时，需要将旧用户的记忆迁移到新用户 ID
- 可以通过复制记忆文件并重命名来实现

### 11.2 如何处理大量用户的记忆存储？

- 系统会自动压缩和总结长期记忆，减少存储量
- 可以考虑定期清理过期的用户记忆
- 对于非常活跃的用户，可以设置更大的记忆容量

### 11.3 如何确保 API 调用的安全性？

- 使用 HTTPS 协议进行 API 调用
- 实现 API 密钥认证
- 限制 API 调用频率，防止滥用

### 11.4 如何处理 API 调用失败的情况？

- 实现重试机制，最多重试 3 次
- 记录失败的 API 调用，便于后续处理
- 提供降级方案，确保系统正常运行

## 12. 注意事项

1. **所有接口请求和响应均为 JSON 格式**
2. **需要在 `.env` 文件中配置通义千问 API 密钥**
3. **首次运行前需要构建知识库**：`python build_knowledge_base.py`
4. **服务默认运行在 `http://localhost:8000`**
5. **可以通过 `http://localhost:8000/docs` 访问自动生成的 API 文档**
6. **每个用户的记忆是独立存储的，通过 `user_id` 进行区分**
7. **系统会自动管理记忆的分层和压缩，无需手动干预**
8. **API 调用频率建议控制在合理范围内，避免过度请求**