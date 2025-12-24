"""
AI Agent 群体对话系统 - 对话管理模块
实现多Agent对话的运行逻辑、轮次控制和数据记录
"""

import json
import random
from datetime import datetime
from typing import List, Dict, Any, Optional
from agent_config import get_all_agents, get_agent_by_id, MODERATOR_AGENT

# ============================================
# DeepSeek API 配置
# ============================================

DEEPSEEK_API_KEY = 'apikey'

# DeepSeek API 配置
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-chat"

# 导入OpenAI库
try:
    from openai import OpenAI
    DEEPSEEK_CLIENT = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL
    )
except ImportError:
    print("警告：未安装 openai 库，请运行: pip install openai")
    DEEPSEEK_CLIENT = None


class Message:
    """对话消息类"""
    
    def __init__(self, agent_id: str, agent_name: str, content: str, 
                 round_num: int, message_id: int, reply_to: Optional[int] = None,
                 timestamp: Optional[str] = None):
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.content = content
        self.round_num = round_num
        self.message_id = message_id
        self.reply_to = reply_to  # 回复的消息ID
        self.timestamp = timestamp or datetime.now().isoformat()
        
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'message_id': self.message_id,
            'agent_id': self.agent_id,
            'agent_name': self.agent_name,
            'content': self.content,
            'round_num': self.round_num,
            'reply_to': self.reply_to,
            'timestamp': self.timestamp
        }


class ConversationManager:
    """对话管理器"""
    
    def __init__(self, topic: str, days: int = 5, auto_save: bool = True):
        self.topic = topic
        self.days = days  # 模拟的讨论天数
        self.agents = get_all_agents()
        self.messages: List[Message] = []
        self.message_counter = 0
        self.current_round = 0
        self.current_day = 1
        self.auto_save = auto_save  # 是否自动实时保存
        self.data_filepath = "conversation_data.json"  # 数据文件路径
        
        # 话题引导点（按天组织）
        self.topic_guides = {
            1: None,  # 第一天：初始观点陈述
            2: "【话题引导】近期有多起AI生成的画作和音乐在拍卖或在线平台上引发争议：部分人认为这些作品具有艺术价值并应受保护，另一些人指出其创意严重依赖于训练数据中人类艺术家的作品。请就'原创性与风格归属'、'训练数据许可与道德'发表看法。",
            3: "【话题引导】不同司法辖区对AI生成作品的版权认定存在差异。有的国家不承认机器作品的著作权，有的允许在特定条件下授予或由使用者/开发者取得权利。请讨论'法律认定'、'收益分配（平台/模型开发者/原始数据提供者）'与'监管可行性'。",
        }
        
        # 记录每个Agent的观点演化
        self.viewpoint_evolution = {agent.agent_id: [] for agent in self.agents}
        
    def add_message(self, agent_id: str, content: str, reply_to: Optional[int] = None) -> Message:
        """添加一条消息"""
        agent = get_agent_by_id(agent_id)
        message = Message(
            agent_id=agent_id,
            agent_name=agent.name,
            content=content,
            round_num=self.current_round,
            message_id=self.message_counter,
            reply_to=reply_to
        )
        self.messages.append(message)
        self.message_counter += 1
        
        # 如果启用自动保存，立即保存到文件（用于实时监控）
        if self.auto_save:
            self._save_conversation_incremental()
        
        return message
    
    def _save_conversation_incremental(self):
        """增量保存对话数据（轻量级，用于实时监控）"""
        try:
            data = {
                'topic': self.topic,
                'total_rounds': self.current_round,
                'total_days': self.current_day,
                'total_messages': len(self.messages),
                'messages': [msg.to_dict() for msg in self.messages],
                'agents': [agent.to_dict() for agent in self.agents]
            }
            
            with open(self.data_filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            # 保存失败不影响主流程，只打印警告
            print(f"实时保存失败（不影响对话继续）: {e}")
    
    def get_conversation_history(self, max_messages: int = 10) -> str:
        """获取最近的对话历史（用于生成上下文）"""
        recent_messages = self.messages[-max_messages:] if len(self.messages) > max_messages else self.messages
        
        history = []
        for msg in recent_messages:
            reply_info = ""
            if msg.reply_to is not None:
                original_msg = next((m for m in self.messages if m.message_id == msg.reply_to), None)
                if original_msg:
                    reply_info = f"（回复 {original_msg.agent_name}）"
            
            history.append(f"{msg.agent_name}{reply_info}：{msg.content}")
        
        return "\n\n".join(history)
    
    def simulate_api_call(self, agent_id: str, conversation_context: str) -> str:
        """
        调用 DeepSeek API 获取 Agent 回复
        """
        agent = get_agent_by_id(agent_id)
        
        # 检查 API 配置
        if DEEPSEEK_CLIENT is None:
            raise ValueError(
                "错误：未安装 openai 库或 API 配置有误。\n"
                "请执行：pip install openai\n"
                "并确保在文件顶部正确配置了 DEEPSEEK_API_KEY"
            )
        
        if DEEPSEEK_API_KEY == 'apikey':
            raise ValueError(
                "错误：请先配置API Key！"
            )
        
        try:
            # 调用 DeepSeek API
            response = DEEPSEEK_CLIENT.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": agent.get_system_prompt(self.topic)
                    },
                    {
                        "role": "user",
                        "content": conversation_context
                    }
                ],
                max_tokens=300,  # 控制回复长度（50-150字约需要100-300 tokens）
                temperature=0.8,  # 控制创造性（0.7-0.9 适合对话场景）
            )
            
            # 提取回复内容
            reply = response.choices[0].message.content.strip()
            
            # 如果回复为空，返回默认回复
            if not reply:
                return "我认同大家的观点，这个问题确实需要多方面考虑。"
            
            return reply
            
        except Exception as e:
            # API 调用失败时的错误处理
            error_msg = f"DeepSeek API 调用失败: {str(e)}\n"
            error_msg += "请检查：\n"
            error_msg += "1. API Key是否正确\n"
            error_msg += "2. 网络连接是否正常\n"
            error_msg += "3. API余额是否充足\n"
            print(error_msg)
            
            # 返回一个默认回复，避免程序中断
            return f"（API调用失败，请检查配置）{agent.name}：我认同大家的观点，这个问题确实需要多方面考虑。"
    
    def run_initial_round(self):
        """第一轮：每个Agent陈述初始观点"""
        print(f"\n{'='*60}")
        print(f"第1天 - 初始观点陈述阶段")
        print(f"主题：{self.topic}")
        print(f"{'='*60}\n")
        
        self.current_round = 0
        self.current_day = 1
        
        for agent in self.agents:
            context = f"""当前讨论主题：{self.topic}

这是论坛讨论的第一轮，请发表你的初始观点（50-100字）。你需要：
1. 简要陈述你对这个主题的基本立场
2. 提出1-2个核心理由
3. 保持你的角色特征

请直接开始发言，不要有多余的说明。"""
            
            response = self.simulate_api_call(agent.agent_id, context)
            message = self.add_message(agent.agent_id, response)
            
            print(f"【{message.agent_name}】")
            print(f"{message.content}\n")
            print("-" * 60)
        
        self.current_round += 1
    
    def run_discussion_round(self, round_num: int, priority_agents: List[str] = None):
        """运行一轮讨论"""
        print(f"\n{'='*60}")
        print(f"第{self.current_day}天 - 第{round_num}轮讨论")
        print(f"{'='*60}\n")
        
        # 如果有话题引导点，先显示
        if self.current_day in self.topic_guides and self.topic_guides[self.current_day]:
            print(f"{self.topic_guides[self.current_day]}\n")
            print("-" * 60)
        
        # 确定本轮发言的Agent
        if priority_agents:
            speaking_agents = [get_agent_by_id(aid) for aid in priority_agents]
        else:
            # 随机选择2-3个Agent发言
            speaking_agents = random.sample(self.agents, random.randint(2, 3))
        
        # 其他Agent可能会回应
        other_agents = [a for a in self.agents if a not in speaking_agents]
        responding_agents = random.sample(other_agents, min(2, len(other_agents)))
        
        all_speakers = speaking_agents + responding_agents
        random.shuffle(all_speakers)
        
        for agent in all_speakers:
            # 构建上下文
            history = self.get_conversation_history(max_messages=8)
            guide = self.topic_guides.get(self.current_day, "")
            
            context = f"""当前讨论主题：{self.topic}

{guide if guide else ''}

【之前的讨论内容】
{history}

现在轮到你发言了。请基于上面的讨论内容：
1. 选择回应某个具体观点（明确说明在回应谁），或者提出新的角度
2. 可以提问、反驳、补充或支持
3. 保持50-150字
4. 保持你的角色特征和立场（但如果遇到特别有说服力的论据，也可以适当调整观点）

请直接开始发言，不要有多余的说明。"""
            
            response = self.simulate_api_call(agent.agent_id, context)
            
            # 尝试识别是否在回应某个特定消息
            reply_to = None
            for prev_msg in reversed(self.messages[-5:]):
                if prev_msg.agent_name in response or "回应" in response or "回复" in response:
                    reply_to = prev_msg.message_id
                    break
            
            message = self.add_message(agent.agent_id, response, reply_to)
            
            print(f"【{message.agent_name}】")
            if reply_to:
                original = next(m for m in self.messages if m.message_id == reply_to)
                print(f"（回复 {original.agent_name}）")
            print(f"{message.content}\n")
            print("-" * 60)
        
        self.current_round += 1
    
    def check_conflict_level(self) -> bool:
        """检查对话是否出现严重对立（简化版）"""
        # 这里可以实现更复杂的冲突检测逻辑
        # 现在简化为：每5轮检查一次，有30%概率触发调解
        if self.current_round % 5 == 0 and random.random() < 0.3:
            return True
        return False
    
    def introduce_moderator(self):
        """引入调解者"""
        print(f"\n{'='*60}")
        print(f"【调解介入】")
        print(f"{'='*60}\n")
        
        history = self.get_conversation_history(max_messages=10)
        
        context = f"""当前讨论主题：{self.topic}

【最近的讨论内容】
{history}

你作为论坛调解员，注意到讨论有些激烈或偏离主题。请：
1. 客观总结各方的核心观点
2. 指出讨论中的共识点和分歧点
3. 引导大家回归建设性对话
4. 50-100字

请直接开始发言。"""
        
        response = self.simulate_api_call("moderator", context)
        message = self.add_message("moderator", response)
        
        print(f"【{message.agent_name}】")
        print(f"{message.content}\n")
        print("-" * 60)
    
    def save_conversation(self, filepath: str = "conversation_data.json"):
        """保存对话数据"""
        # 检查是否有moderator的消息，如果有则包含moderator
        has_moderator = any(msg.agent_id == "moderator" for msg in self.messages)
        agents_to_save = list(self.agents)
        if has_moderator:
            # 确保moderator在agents列表中
            if not any(agent.agent_id == "moderator" for agent in agents_to_save):
                agents_to_save.append(MODERATOR_AGENT)
        
        data = {
            'topic': self.topic,
            'total_rounds': self.current_round,
            'total_days': self.current_day,
            'total_messages': len(self.messages),
            'messages': [msg.to_dict() for msg in self.messages],
            'agents': [agent.to_dict() for agent in agents_to_save]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"\n对话数据已保存到 {filepath}")
    
    def export_readable_transcript(self, filepath: str = "reports/conversation_transcript.txt"):
        """导出可读的对话记录"""
        import os
        # 确保输出目录存在
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else 'reports', exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write(f"AI Agent 群体对话记录\n")
            f.write(f"主题：{self.topic}\n")
            f.write(f"时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"总轮次：{self.current_round}  总消息数：{len(self.messages)}\n")
            f.write("=" * 70 + "\n\n")
            
            current_day = 0
            for msg in self.messages:
                # 检查是否是新的一天
                day = (msg.round_num // 5) + 1  # 简化：每5轮算一天
                if day != current_day:
                    current_day = day
                    f.write(f"\n{'='*70}\n")
                    f.write(f"第 {current_day} 天\n")
                    f.write(f"{'='*70}\n\n")
                
                reply_info = ""
                if msg.reply_to is not None:
                    original = next((m for m in self.messages if m.message_id == msg.reply_to), None)
                    if original:
                        reply_info = f" (回复 {original.agent_name})"
                
                f.write(f"[{msg.timestamp}] [{msg.agent_name}]{reply_info}\n")
                f.write(f"{msg.content}\n")
                f.write("-" * 70 + "\n\n")
        
        print(f"可读对话记录已导出到 {filepath}")


def run_simulation(topic: str, rounds_per_day: int = 40, days: int = 5, auto_save: bool = True):
    """
    运行完整的对话模拟
    
    参数:
        topic: 讨论主题
        rounds_per_day: 每天讨论轮数
        days: 讨论天数
        auto_save: 是否自动实时保存（默认True，用于实时监控面板）
    """
    print("\n" + "="*70)
    print("AI Agent 群体对话系统 - 开始运行")
    print("="*70)
    if auto_save:
        print("实时保存已启用，监控面板可以实时查看对话进展")
    print("="*70)
    
    manager = ConversationManager(topic, days, auto_save=auto_save)
    
    # 第一轮：初始观点陈述
    manager.run_initial_round()
    
    # 后续多轮讨论
    for day in range(1, days + 1):
        manager.current_day = day
        
        for round_num in range(1, rounds_per_day + 1):
            manager.run_discussion_round(round_num)
            
            # 检查是否需要调解
            if manager.check_conflict_level():
                manager.introduce_moderator()
    
    # 保存数据
    manager.save_conversation()
    manager.export_readable_transcript()
    
    print("\n" + "="*70)
    print("对话模拟完成！")
    print(f"总计：{len(manager.messages)} 条消息，{manager.current_round} 轮对话")
    print("="*70)
    
    return manager


if __name__ == "__main__":
    # 从配置文件读取参数
    try:
        from config import TOPIC, DAYS, ROUNDS_PER_DAY, AUTO_SAVE
        topic = TOPIC
        days = DAYS
        rounds_per_day = ROUNDS_PER_DAY
        auto_save = AUTO_SAVE
        print(f"从 config.py 读取配置：{days}天，每天{rounds_per_day}轮")
    except ImportError:
        # 如果没有配置文件，使用默认值
        topic = "AI生成的艺术作品（如绘画、音乐、小说）是否应享有与人类创作者同等的版权保护？"
        days = 3
        rounds_per_day = 3
        auto_save = True
        print("未找到 config.py，使用默认配置：3天，每天3轮")

    # 运行模拟
    manager = run_simulation(topic, rounds_per_day=rounds_per_day, days=days, auto_save=auto_save)
