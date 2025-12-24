"""
AI Agent 群体对话系统 - 时间序列分析模块
分析观点、情绪和交互模式的动态演化
"""

import json
import re
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


class TimeSeriesAnalyzer:
    """时间序列分析器"""
    
    def __init__(self, data_file: str = "conversation_data.json"):
        """加载对话数据"""
        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.messages = self.data['messages']
        # load agents and prefer English display names from agents_config.json when available
        self.agents = {agent['agent_id']: agent for agent in self.data['agents']}
        try:
            with open('agents_config.json', 'r', encoding='utf-8') as af:
                cfg = json.load(af)
                cfg_map = {a['agent_id']: a.get('name', None) for a in cfg.get('agents', [])}
                if 'moderator' in cfg:
                    mod = cfg['moderator']
                    cfg_map[mod['agent_id']] = mod.get('name', cfg_map.get(mod['agent_id']))
                for aid in list(self.agents.keys()):
                    if aid in cfg_map and cfg_map[aid]:
                        self.agents[aid]['name'] = cfg_map[aid]
        except Exception:
            pass
        self.topic = self.data['topic']
        
        # 情绪关键词
        self.emotion_keywords = {
            '积极': ['支持', '赞同', '同意', '很好', '优秀', '有效', '成功', '进步', '希望', '乐观'],
            '消极': ['反对', '担忧', '问题', '困难', '失败', '风险', '危险', '不行', '不好', '怀疑'],
            '焦虑': ['担心', '害怕', '忧虑', '不安', '紧张', '恐怕'],
        }
    
    def analyze_stance_timeseries(self) -> Dict[str, Any]:
        """分析立场的时间序列变化"""
        # 按轮次统计立场
        stance_by_round = defaultdict(lambda: {'支持': 0, '反对': 0, '中立': 0})
        
        support_keywords = ['支持', '赞同', '同意', '可行', '值得', '应该']
        oppose_keywords = ['反对', '不同意', '不可行', '不行', '担忧']
        
        for msg in self.messages:
            round_num = msg['round_num']
            content = msg['content']
            
            support_count = sum(1 for kw in support_keywords if kw in content)
            oppose_count = sum(1 for kw in oppose_keywords if kw in content)
            
            if support_count > oppose_count:
                stance_by_round[round_num]['支持'] += 1
            elif oppose_count > support_count:
                stance_by_round[round_num]['反对'] += 1
            else:
                stance_by_round[round_num]['中立'] += 1
        
        # 转换为时间序列数据
        rounds = sorted(stance_by_round.keys())
        support_series = [stance_by_round[r]['支持'] for r in rounds]
        oppose_series = [stance_by_round[r]['反对'] for r in rounds]
        neutral_series = [stance_by_round[r]['中立'] for r in rounds]
        
        # 计算趋势（线性回归斜率）
        if len(rounds) > 1:
            support_trend = np.polyfit(rounds, support_series, 1)[0]
            oppose_trend = np.polyfit(rounds, oppose_series, 1)[0]
        else:
            support_trend = 0.0
            oppose_trend = 0.0
        
        return {
            'rounds': rounds,
            'support_series': support_series,
            'oppose_series': oppose_series,
            'neutral_series': neutral_series,
            'support_trend': float(support_trend),
            'oppose_trend': float(oppose_trend),
            'data_by_round': dict(stance_by_round)
        }
    
    def analyze_emotion_timeseries(self) -> Dict[str, Any]:
        """分析情绪的时间序列变化"""
        # 按轮次统计情绪
        emotion_by_round = defaultdict(lambda: defaultdict(int))
        
        for msg in self.messages:
            round_num = msg['round_num']
            content = msg['content']
            
            for emotion, keywords in self.emotion_keywords.items():
                count = sum(1 for kw in keywords if kw in content)
                emotion_by_round[round_num][emotion] += count
        
        # 转换为时间序列数据
        rounds = sorted(emotion_by_round.keys())
        emotion_series = {}
        
        for emotion in self.emotion_keywords.keys():
            emotion_series[emotion] = [emotion_by_round[r].get(emotion, 0) for r in rounds]
        
        # 计算情绪波动（标准差）
        emotion_volatility = {}
        for emotion, series in emotion_series.items():
            if len(series) > 1:
                emotion_volatility[emotion] = float(np.std(series))
            else:
                emotion_volatility[emotion] = 0.0
        
        return {
            'rounds': rounds,
            'emotion_series': emotion_series,
            'emotion_volatility': emotion_volatility,
            'data_by_round': {r: dict(emotion_by_round[r]) for r in rounds}
        }
    
    def analyze_interaction_timeseries(self) -> Dict[str, Any]:
        """分析交互模式的时间序列变化"""
        # 按轮次统计交互指标
        interaction_by_round = defaultdict(lambda: {
            'total_messages': 0,
            'reply_count': 0,
            'unique_agents': set(),
            'avg_message_length': []
        })
        
        for msg in self.messages:
            round_num = msg['round_num']
            interaction_by_round[round_num]['total_messages'] += 1
            interaction_by_round[round_num]['unique_agents'].add(msg['agent_id'])
            interaction_by_round[round_num]['avg_message_length'].append(len(msg['content']))
            
            if msg['reply_to'] is not None:
                interaction_by_round[round_num]['reply_count'] += 1
        
        # 转换为时间序列
        rounds = sorted(interaction_by_round.keys())
        message_count_series = [interaction_by_round[r]['total_messages'] for r in rounds]
        reply_ratio_series = [
            interaction_by_round[r]['reply_count'] / max(interaction_by_round[r]['total_messages'], 1)
            for r in rounds
        ]
        agent_diversity_series = [
            len(interaction_by_round[r]['unique_agents'])
            for r in rounds
        ]
        avg_length_series = [
            np.mean(interaction_by_round[r]['avg_message_length']) if interaction_by_round[r]['avg_message_length'] else 0
            for r in rounds
        ]
        
        return {
            'rounds': rounds,
            'message_count_series': message_count_series,
            'reply_ratio_series': reply_ratio_series,
            'agent_diversity_series': agent_diversity_series,
            'avg_length_series': avg_length_series,
            'data_by_round': {
                r: {
                    'total_messages': interaction_by_round[r]['total_messages'],
                    'reply_count': interaction_by_round[r]['reply_count'],
                    'unique_agents': len(interaction_by_round[r]['unique_agents']),
                    'avg_length': np.mean(interaction_by_round[r]['avg_message_length']) if interaction_by_round[r]['avg_message_length'] else 0
                }
                for r in rounds
            }
        }
    
    def analyze_agent_activity_timeseries(self) -> Dict[str, Any]:
        """分析各Agent活跃度的时间序列"""
        # 按轮次和Agent统计
        activity_by_round_agent = defaultdict(lambda: defaultdict(int))
        
        for msg in self.messages:
            round_num = msg['round_num']
            agent_id = msg['agent_id']
            activity_by_round_agent[round_num][agent_id] += 1
        
        # 转换为时间序列（每个Agent）
        rounds = sorted(activity_by_round_agent.keys())
        agent_activity_series = {}
        
        for agent_id in self.agents.keys():
            agent_activity_series[agent_id] = [
                activity_by_round_agent[r].get(agent_id, 0) for r in rounds
            ]
        
        # 计算活跃度趋势
        agent_trends = {}
        for agent_id, series in agent_activity_series.items():
            if len(rounds) > 1 and sum(series) > 0:
                trend = np.polyfit(rounds, series, 1)[0]
                agent_trends[agent_id] = {
                    'trend': float(trend),
                    'name': self.agents[agent_id]['name'],
                    'total_activity': sum(series)
                }
            else:
                agent_trends[agent_id] = {
                    'trend': 0.0,
                    'name': self.agents[agent_id]['name'],
                    'total_activity': sum(series)
                }
        
        return {
            'rounds': rounds,
            'agent_activity_series': agent_activity_series,
            'agent_trends': agent_trends
        }
    
    def detect_turning_points(self, series: List[float], threshold: float = 0.3) -> List[int]:
        """检测时间序列中的转折点"""
        if len(series) < 3:
            return []
        
        turning_points = []
        for i in range(1, len(series) - 1):
            prev_diff = series[i] - series[i-1]
            next_diff = series[i+1] - series[i]
            
            # 如果方向改变且变化幅度超过阈值
            if prev_diff * next_diff < 0 and abs(prev_diff) > threshold:
                turning_points.append(i)
        
        return turning_points
    
    def visualize_timeseries(self, output_dir: str = "figures"):
        """可视化时间序列数据"""
        import os
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 立场演化
        stance_data = self.analyze_stance_timeseries()
        self._plot_stance_timeseries(stance_data, output_dir)
        
        # 2. 情绪演化
        emotion_data = self.analyze_emotion_timeseries()
        self._plot_emotion_timeseries(emotion_data, output_dir)
        
        # 3. 交互模式演化
        interaction_data = self.analyze_interaction_timeseries()
        self._plot_interaction_timeseries(interaction_data, output_dir)
        
        # 4. Agent活跃度演化
        activity_data = self.analyze_agent_activity_timeseries()
        self._plot_agent_activity_timeseries(activity_data, output_dir)
        
        print(f"时间序列图表已生成到 {output_dir}")
    
    def _plot_stance_timeseries(self, data: Dict[str, Any], output_dir: str):
        """绘制立场时间序列"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        rounds = data['rounds']
        ax.plot(rounds, data['support_series'], marker='o', label='Support', linewidth=2)
        ax.plot(rounds, data['oppose_series'], marker='s', label='Oppose', linewidth=2)
        ax.plot(rounds, data['neutral_series'], marker='^', label='Neutral', linewidth=2)

        ax.set_xlabel('Round')
        ax.set_ylabel('Number of Agents')
        ax.set_title('Stance Evolution Time Series')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/stance_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_emotion_timeseries(self, data: Dict[str, Any], output_dir: str):
        """绘制情绪时间序列"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        rounds = data['rounds']
        # map Chinese emotion keys to English labels for display
        emotion_label_map = {'积极': 'Positive', '消极': 'Negative', '焦虑': 'Anxious'}
        for emotion, series in data['emotion_series'].items():
            label = emotion_label_map.get(emotion, emotion)
            ax.plot(rounds, series, marker='o', label=label, linewidth=2)

        ax.set_xlabel('Round')
        ax.set_ylabel('Keyword Occurrence Count')
        ax.set_title('Emotion Evolution Time Series')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/emotion_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_interaction_timeseries(self, data: Dict[str, Any], output_dir: str):
        """绘制交互模式时间序列"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        rounds = data['rounds']
        
        axes[0, 0].plot(rounds, data['message_count_series'], marker='o', color='blue')
        axes[0, 0].set_title('Message Count Over Rounds')
        axes[0, 0].set_xlabel('Round')
        axes[0, 0].set_ylabel('Message Count')
        axes[0, 0].grid(alpha=0.3)

        axes[0, 1].plot(rounds, data['reply_ratio_series'], marker='s', color='green')
        axes[0, 1].set_title('Reply Ratio Over Rounds')
        axes[0, 1].set_xlabel('Round')
        axes[0, 1].set_ylabel('Reply Ratio')
        axes[0, 1].grid(alpha=0.3)

        axes[1, 0].plot(rounds, data['agent_diversity_series'], marker='^', color='orange')
        axes[1, 0].set_title('Participating Agent Diversity')
        axes[1, 0].set_xlabel('Round')
        axes[1, 0].set_ylabel('Number of Unique Agents')
        axes[1, 0].grid(alpha=0.3)

        axes[1, 1].plot(rounds, data['avg_length_series'], marker='d', color='red')
        axes[1, 1].set_title('Average Message Length')
        axes[1, 1].set_xlabel('Round')
        axes[1, 1].set_ylabel('Average Length (chars)')
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/interaction_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_agent_activity_timeseries(self, data: Dict[str, Any], output_dir: str):
        """绘制Agent活跃度时间序列"""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        rounds = data['rounds']
        for agent_id, series in data['agent_activity_series'].items():
            agent_name = self.agents[agent_id]['name']
            ax.plot(rounds, series, marker='o', label=agent_name, linewidth=2, alpha=0.7)
        
        ax.set_xlabel('Round')
        ax.set_ylabel('Message Count')
        ax.set_title('Agent Activity Over Time')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/agent_activity_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_timeseries_report(self) -> Dict[str, Any]:
        """生成时间序列分析报告"""
        print("正在进行时间序列分析...")
        
        results = {
            'stance_timeseries': self.analyze_stance_timeseries(),
            'emotion_timeseries': self.analyze_emotion_timeseries(),
            'interaction_timeseries': self.analyze_interaction_timeseries(),
            'agent_activity_timeseries': self.analyze_agent_activity_timeseries()
        }
        
        return results


if __name__ == "__main__":
    analyzer = TimeSeriesAnalyzer()
    results = analyzer.generate_timeseries_report()
    
    print("\n" + "="*70)
    print("时间序列分析结果")
    print("="*70)
    
    print("\n【立场演化趋势】")
    stance_data = results['stance_timeseries']
    print(f"支持趋势斜率: {stance_data['support_trend']:.3f}")
    print(f"反对趋势斜率: {stance_data['oppose_trend']:.3f}")
    
    print("\n【情绪波动】")
    emotion_data = results['emotion_timeseries']
    for emotion, volatility in emotion_data['emotion_volatility'].items():
        print(f"  {emotion}: {volatility:.3f}")
    
    print("\n【Agent活跃度趋势】")
    activity_data = results['agent_activity_timeseries']
    sorted_trends = sorted(activity_data['agent_trends'].items(), 
                          key=lambda x: x[1]['trend'], reverse=True)
    for agent_id, trend_info in sorted_trends[:5]:
        print(f"  {trend_info['name']}: 趋势={trend_info['trend']:.3f}, "
              f"总活跃度={trend_info['total_activity']}")
    
        # 生成可视化
        analyzer.visualize_timeseries("figures")


