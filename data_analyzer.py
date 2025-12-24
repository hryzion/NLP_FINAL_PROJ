"""
AI Agent 群体对话系统 - 数据分析模块
分析观点演化、情绪传递、群体交互模式
"""

import json
import re
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


class ConversationAnalyzer:
    """对话分析器"""
    
    def __init__(self, data_file: str = "conversation_data.json"):
        """加载对话数据"""
        self.data_file = data_file
        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.messages = self.data['messages']
        # load agents from conversation data, but prefer English display names from agents_config.json if available
        self.agents = {agent['agent_id']: agent for agent in self.data['agents']}
        try:
            with open('agents_config.json', 'r', encoding='utf-8') as af:
                cfg = json.load(af)
                cfg_map = {a['agent_id']: a.get('name', None) for a in cfg.get('agents', [])}
                # moderator may be under 'moderator'
                if 'moderator' in cfg:
                    mod = cfg['moderator']
                    cfg_map[mod['agent_id']] = mod.get('name', cfg_map.get(mod['agent_id']))

                # override agent display names if english names present in agents_config.json
                for aid in list(self.agents.keys()):
                    if aid in cfg_map and cfg_map[aid]:
                        # keep other fields, only replace name for display
                        self.agents[aid]['name'] = cfg_map[aid]
        except Exception:
            # if config not present or invalid, continue with names from data file
            pass
        self.topic = self.data['topic']
        
        # 情绪关键词字典
        self.emotion_keywords = {
            '积极': ['支持', '赞同', '同意', '很好', '优秀', '有效', '成功', '进步', '希望', '乐观', '受益'],
            '消极': ['反对', '担忧', '焦虑', '问题', '困难', '失败', '风险', '危险', '不行', '不好', '怀疑'],
            '中性': ['认为', '觉得', '建议', '需要', '可以', '应该', '考虑', '分析', '研究', '数据'],
            '焦虑': ['担心', '害怕', '忧虑', '不安', '紧张', '恐怕', '怎么办'],
            '愤怒': ['荒谬', '不可理喻', '太过分', '简直', '岂有此理'],
        }
        
        # 观点关键词
        self.stance_keywords = {
            '强支持': ['强烈支持', '完全赞同', '必须', '一定要', '绝对'],
            '支持': ['支持', '赞同', '同意', '可行', '值得'],
            '中立': ['中立', '需要考虑', '有待', '可能', '或许'],
            '反对': ['反对', '不同意', '质疑', '不可行'],
            '强反对': ['坚决反对', '完全不同意', '绝不', '决不能'],
        }
    
    def analyze_emotion_distribution(self) -> Dict[str, Dict[str, int]]:
        """分析情绪分布"""
        emotion_by_agent = defaultdict(lambda: defaultdict(int))
        
        for msg in self.messages:
            content = msg['content']
            agent_id = msg['agent_id']
            
            for emotion, keywords in self.emotion_keywords.items():
                for keyword in keywords:
                    if keyword in content:
                        emotion_by_agent[agent_id][emotion] += 1
        
        return dict(emotion_by_agent)
    
    def analyze_stance_evolution(self) -> Dict[str, List[Tuple[int, str]]]:
        """分析观点演化"""
        stance_evolution = defaultdict(list)
        
        for msg in self.messages:
            content = msg['content']
            agent_id = msg['agent_id']
            round_num = msg['round_num']
            
            # 跳过moderator或不在agents列表中的agent
            if agent_id not in self.agents:
                continue
            
            # 识别当前发言的立场
            detected_stance = '中立'
            for stance, keywords in self.stance_keywords.items():
                for keyword in keywords:
                    if keyword in content:
                        detected_stance = stance
                        break
                if detected_stance != '中立':
                    break
            
            stance_evolution[agent_id].append((round_num, detected_stance))
        
        return dict(stance_evolution)
    
    def analyze_interaction_network(self) -> Dict[str, Any]:
        """分析交互网络"""
        # 统计回复关系
        reply_count = defaultdict(lambda: defaultdict(int))
        
        for msg in self.messages:
            if msg['reply_to'] is not None:
                # 找到被回复的消息
                replied_msg = next((m for m in self.messages if m['message_id'] == msg['reply_to']), None)
                if replied_msg:
                    reply_count[msg['agent_id']][replied_msg['agent_id']] += 1
        
        # 统计每个Agent的发言次数（只统计在agents列表中的）
        message_count = Counter(msg['agent_id'] for msg in self.messages 
                               if msg['agent_id'] in self.agents)
        
        # 计算中心性（简化版：基于发言次数和被回复次数，排除moderator）
        centrality = {}
        for agent_id in self.agents.keys():
            if agent_id == 'moderator':
                continue  # 跳过moderator
            sent = message_count.get(agent_id, 0)
            received = sum(reply_count[other].get(agent_id, 0) for other in reply_count)
            centrality[agent_id] = sent + received * 1.5  # 被回复权重更高
        
        return {
            'reply_network': dict(reply_count),
            'message_count': dict(message_count),
            'centrality': centrality
        }
    
    def identify_key_roles(self, interaction_data: Dict[str, Any]) -> Dict[str, List[str]]:
        """识别关键角色"""
        centrality = interaction_data['centrality']
        message_count = interaction_data['message_count']
        reply_network = interaction_data['reply_network']
        
        # 按中心性排序
        sorted_agents = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
        
        roles = {
            '观点引领者': [],  # 中心性最高的
            '话题推动者': [],  # 发言最多的
            '争议制造者': [],  # 引发最多回复的
        }
        
        # 观点引领者：中心性最高的2个（排除moderator）
        roles['观点引领者'] = [self.agents[aid]['name'] for aid, _ in sorted_agents[:2] 
                               if aid in self.agents and aid != 'moderator']
        
        # 话题推动者：发言最多的2个（排除moderator）
        top_speakers = [(aid, count) for aid, count in sorted(message_count.items(), key=lambda x: x[1], reverse=True) 
                       if aid in self.agents and aid != 'moderator'][:2]
        roles['话题推动者'] = [self.agents[aid]['name'] for aid, _ in top_speakers if aid in self.agents]
        
        # 争议制造者：被回复最多的2个（排除moderator）
        replied_count = defaultdict(int)
        for from_agent in reply_network:
            for to_agent, count in reply_network[from_agent].items():
                if to_agent in self.agents and to_agent != 'moderator':
                    replied_count[to_agent] += count
        
        top_replied = sorted(replied_count.items(), key=lambda x: x[1], reverse=True)[:2]
        roles['争议制造者'] = [self.agents[aid]['name'] for aid, _ in top_replied if aid in self.agents]
        
        return roles
    
    def analyze_consensus_formation(self) -> Dict[str, Any]:
        """分析共识形成"""
        # 统计每轮对话中各立场的分布
        stance_by_round = defaultdict(lambda: defaultdict(int))
        
        for msg in self.messages:
            content = msg['content']
            round_num = msg['round_num']
            
            # 简化版：统计支持/反对/中立
            if any(kw in content for kw in ['支持', '赞同', '同意', '可行']):
                stance_by_round[round_num]['支持'] += 1
            elif any(kw in content for kw in ['反对', '不同意', '不可行']):
                stance_by_round[round_num]['反对'] += 1
            else:
                stance_by_round[round_num]['中立'] += 1
        
        # 检查是否形成共识（某一立场占比>60%）
        consensus_rounds = []
        for round_num, stances in stance_by_round.items():
            total = sum(stances.values())
            for stance, count in stances.items():
                if count / total > 0.6:
                    consensus_rounds.append({
                        'round': round_num,
                        'stance': stance,
                        'ratio': count / total
                    })
        
        return {
            'stance_by_round': dict(stance_by_round),
            'consensus_rounds': consensus_rounds
        }
    
    def generate_analysis_report(self, output_file: str = "reports/analysis_report.txt"):
        """生成分析报告"""
        report = []
        report.append("=" * 70)
        report.append("AI Agent 群体对话 - 数据分析报告")
        report.append("=" * 70)
        report.append(f"\n主题：{self.topic}")
        report.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"总消息数：{len(self.messages)}")
        report.append(f"参与Agent数：{len(self.agents)}\n")
        
        # 1. 情绪分析
        report.append("\n" + "="*70)
        report.append("一、情绪分析")
        report.append("="*70)
        
        emotion_dist = self.analyze_emotion_distribution()
        for agent_id, emotions in emotion_dist.items():
            if agent_id not in self.agents:
                continue
            agent_name = self.agents[agent_id]['name']
            report.append(f"\n【{agent_name}】")
            total_emotions = sum(emotions.values())
            for emotion, count in sorted(emotions.items(), key=lambda x: x[1], reverse=True):
                if count > 0:
                    percentage = (count / total_emotions) * 100
                    report.append(f"  {emotion}: {count} 次 ({percentage:.1f}%)")
        
        # 2. 观点演化分析
        report.append("\n" + "="*70)
        report.append("二、观点演化分析")
        report.append("="*70)
        
        stance_evolution = self.analyze_stance_evolution()
        for agent_id, evolution in stance_evolution.items():
            if agent_id not in self.agents:
                continue
            agent_name = self.agents[agent_id]['name']
            if len(evolution) > 0:
                initial_stance = evolution[0][1]
                final_stance = evolution[-1][1]
                report.append(f"\n【{agent_name}】")
                report.append(f"  初始立场：{initial_stance}")
                report.append(f"  最终立场：{final_stance}")
                
                if initial_stance != final_stance:
                    report.append(f"  观点发生变化")
                else:
                    report.append(f"  立场保持一致")
        
        # 3. 交互网络分析
        report.append("\n" + "="*70)
        report.append("三、交互网络分析")
        report.append("="*70)
        
        interaction_data = self.analyze_interaction_network()
        
        report.append("\n【发言统计】")
        for agent_id, count in sorted(interaction_data['message_count'].items(), 
                                      key=lambda x: x[1], reverse=True):
            agent_name = self.agents[agent_id]['name']
            report.append(f"  {agent_name}: {count} 条消息")
        
        report.append("\n【中心性排名】")
        for agent_id, score in sorted(interaction_data['centrality'].items(), 
                                      key=lambda x: x[1], reverse=True):
            agent_name = self.agents[agent_id]['name']
            report.append(f"  {agent_name}: {score:.1f}")
        
        # 4. 关键角色识别
        report.append("\n" + "="*70)
        report.append("四、关键角色识别")
        report.append("="*70)
        
        key_roles = self.identify_key_roles(interaction_data)
        for role_type, agents in key_roles.items():
            report.append(f"\n【{role_type}】")
            for agent_name in agents:
                report.append(f"  - {agent_name}")
        
        # 5. 共识形成分析
        report.append("\n" + "="*70)
        report.append("五、共识形成分析")
        report.append("="*70)
        
        consensus_data = self.analyze_consensus_formation()
        
        report.append("\n【各轮立场分布】")
        for round_num in sorted(consensus_data['stance_by_round'].keys()):
            stances = consensus_data['stance_by_round'][round_num]
            report.append(f"\n第{round_num}轮：")
            for stance, count in stances.items():
                report.append(f"  {stance}: {count} 人")
        
        if consensus_data['consensus_rounds']:
            report.append("\n【共识形成轮次】")
            for consensus in consensus_data['consensus_rounds']:
                report.append(f"  第{consensus['round']}轮：{consensus['stance']} "
                            f"({consensus['ratio']*100:.1f}%)")
        else:
            report.append("\n未形成明显共识（无单一立场占比>60%）")
        
        # 6. 高级评价指标（如果可用）
        try:
            from advanced_metrics import AdvancedMetricsAnalyzer
            advanced_analyzer = AdvancedMetricsAnalyzer(self.data_file if hasattr(self, 'data_file') else "conversation_data.json")
            advanced_results = advanced_analyzer.generate_advanced_report()
            
            report.append("\n" + "="*70)
            report.append("六、高级评价指标")
            report.append("="*70)
            
            # 观点相似度
            sim_data = advanced_results['viewpoint_similarity']
            report.append(f"\n【观点相似度】")
            report.append(f"平均相似度：{sim_data['average_similarity']:.3f}")
            if sim_data['most_similar']:
                report.append(f"最相似Agent对：{sim_data['most_similar']['agent1']} vs {sim_data['most_similar']['agent2']} "
                            f"(相似度：{sim_data['most_similar']['similarity']:.3f})")
            
            # 影响力传播
            inf_data = advanced_results['influence_propagation']
            report.append(f"\n【影响力传播】")
            report.append(f"总回复链数：{inf_data['total_reply_chains']}")
            report.append("影响力排名：")
            for i, agent in enumerate(inf_data['top_influencers'], 1):
                report.append(f"  {i}. {agent['name']}: {agent['score']:.2f}")
            
            # 对话质量
            qual_data = advanced_results['conversation_quality']
            report.append(f"\n【对话质量】")
            report.append(f"连贯性：{qual_data['coherence']:.3f}")
            report.append(f"相关性：{qual_data['relevance']:.3f}")
            report.append(f"多样性：{qual_data['diversity']:.3f}")
            report.append(f"参与度：{qual_data['engagement']:.3f}")
            report.append(f"总体质量：{qual_data['overall_quality']:.3f}")
            
            # 观点极化
            pol_data = advanced_results['polarization']
            report.append(f"\n【观点极化】")
            report.append(f"极化指数：{pol_data['polarization_index']:.3f}")
            report.append(f"平均立场：{pol_data['average_stance']:.3f}")
            
            # 网络中心性
            cent_data = advanced_results['network_centrality']
            report.append(f"\n【网络中心性】")
            for i, agent in enumerate(cent_data['top_central_agents'], 1):
                report.append(f"  {i}. {agent['name']}: {agent['score']:.3f}")
        except Exception as e:
            report.append("\n" + "="*70)
            report.append("六、高级评价指标")
            report.append("="*70)
            report.append(f"\n（高级分析模块未加载：{e}）")
        
        # 7. 语义分析（如果可用）
        try:
            from semantic_analyzer import SemanticAnalyzer
            semantic_analyzer = SemanticAnalyzer(self.data_file if hasattr(self, 'data_file') else "conversation_data.json")
            semantic_results = semantic_analyzer.generate_semantic_report()
            
            report.append("\n" + "="*70)
            report.append("七、语义分析")
            report.append("="*70)
            
            # 关键词
            report.append(f"\n【关键词短语（Top 10）】")
            for phrase, score in semantic_results['key_phrases'][:10]:
                report.append(f"  {phrase}: {score:.3f}")
            
            # 观点聚类
            if 'error' not in semantic_results['viewpoint_clusters']:
                report.append(f"\n【观点聚类】")
                for cluster in semantic_results['viewpoint_clusters']['clusters']:
                    report.append(f"聚类 {cluster['cluster_id']} (大小: {cluster['size']}):")
                    report.append(f"  代表文本: {cluster['representative_text']}")
            
            # 语义多样性
            div_data = semantic_results['semantic_diversity']
            if 'diversity' in div_data:
                report.append(f"\n【语义多样性】")
                report.append(f"多样性指数：{div_data['diversity']:.3f}")
        except Exception as e:
            report.append("\n" + "="*70)
            report.append("七、语义分析")
            report.append("="*70)
            report.append(f"\n（语义分析模块未加载：{e}）")
        
        # 8. 时间序列分析（如果可用）
        try:
            from time_series_analyzer import TimeSeriesAnalyzer
            ts_analyzer = TimeSeriesAnalyzer(self.data_file if hasattr(self, 'data_file') else "conversation_data.json")
            ts_results = ts_analyzer.generate_timeseries_report()
            
            report.append("\n" + "="*70)
            report.append("八、时间序列分析")
            report.append("="*70)
            
            # 立场趋势
            stance_ts = ts_results['stance_timeseries']
            report.append(f"\n【立场演化趋势】")
            report.append(f"支持趋势斜率：{stance_ts['support_trend']:.3f}")
            report.append(f"反对趋势斜率：{stance_ts['oppose_trend']:.3f}")
            
            # 情绪波动
            emotion_ts = ts_results['emotion_timeseries']
            report.append(f"\n【情绪波动】")
            for emotion, volatility in emotion_ts['emotion_volatility'].items():
                report.append(f"  {emotion}：{volatility:.3f}")
        except Exception as e:
            report.append("\n" + "="*70)
            report.append("八、时间序列分析")
            report.append("="*70)
            report.append(f"\n（时间序列分析模块未加载：{e}）")
        
        # 9. 总结
        report.append("\n" + "="*70)
        report.append("九、总体评估")
        report.append("="*70)
        
        total_agents = len(self.agents)
        active_agents = len([a for a in interaction_data['message_count'].values() if a > 2])
        
        report.append(f"\n活跃度：{active_agents}/{total_agents} 个Agent积极参与（发言>2次）")
        report.append(f"观点多样性：{'高' if len(stance_evolution) > 5 else '中等'}")
        report.append(f"情绪丰富度：{'较高' if len(emotion_dist) > 5 else '一般'}")
        
        # 确保输出目录存在
        import os
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else 'reports', exist_ok=True)
        
        # 写入文件
        report_text = "\n".join(report)
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"分析报告已生成：{output_file}")
        return report_text
    
    def visualize_data(self, output_dir: str = "figures"):
        """生成可视化图表"""
        import os
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 情绪分布图
        self._plot_emotion_distribution(output_dir)
        
        # 2. 发言次数分布
        self._plot_message_count(output_dir)
        
        # 3. 立场演化趋势
        self._plot_stance_evolution(output_dir)
        
        print(f"可视化图表已生成到 {output_dir}")
    
    def _plot_emotion_distribution(self, output_dir: str):
        """绘制情绪分布图"""
        emotion_dist = self.analyze_emotion_distribution()
        
        fig, ax = plt.subplots(figsize=(12, 6))

        agents = [aid for aid in emotion_dist.keys() if aid in self.agents]
        agent_names = [self.agents[aid]['name'] for aid in agents]
        # keep internal emotion keys in Chinese for analysis, provide English labels for display
        emotions = ['积极', '消极', '中性', '焦虑']
        labels = ['Positive', 'Negative', 'Neutral', 'Anxious']

        data = []
        for emotion in emotions:
            data.append([emotion_dist[aid].get(emotion, 0) for aid in agents])

        x = range(len(agent_names))
        width = 0.2

        for i, (emotion, values) in enumerate(zip(emotions, data)):
            offset = width * (i - 1.5)
            ax.bar([p + offset for p in x], values, width, label=labels[i])

        ax.set_xlabel('Agent')
        ax.set_ylabel('Keyword Occurrence Count')
        ax.set_title('Emotion Tendency Distribution by Agent')
        ax.set_xticks(x)
        ax.set_xticklabels(agent_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/emotion_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_message_count(self, output_dir: str):
        """绘制发言次数分布"""
        interaction_data = self.analyze_interaction_network()
        message_count = interaction_data['message_count']
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        agents = [aid for aid in sorted(message_count.keys(), key=lambda x: message_count[x], reverse=True) 
                 if aid in self.agents]
        agent_names = [self.agents[aid]['name'] for aid in agents]
        counts = [message_count[aid] for aid in agents]
        
        bars = ax.bar(agent_names, counts, color='steelblue', alpha=0.7)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom')

        ax.set_xlabel('Agent')
        ax.set_ylabel('Number of Messages')
        ax.set_title('Message Count per Agent')
        plt.xticks(rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/message_count.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_stance_evolution(self, output_dir: str):
        """绘制立场演化趋势"""
        consensus_data = self.analyze_consensus_formation()
        stance_by_round = consensus_data['stance_by_round']
        
        if not stance_by_round:
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        rounds = sorted(stance_by_round.keys())
        support = [stance_by_round[r].get('支持', 0) for r in rounds]
        oppose = [stance_by_round[r].get('反对', 0) for r in rounds]
        neutral = [stance_by_round[r].get('中立', 0) for r in rounds]

        ax.plot(rounds, support, marker='o', label='Support', linewidth=2)
        ax.plot(rounds, oppose, marker='s', label='Oppose', linewidth=2)
        ax.plot(rounds, neutral, marker='^', label='Neutral', linewidth=2)

        ax.set_xlabel('Round')
        ax.set_ylabel('Number of Agents')
        ax.set_title('Stance Distribution Over Rounds')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/stance_evolution.png', dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """主函数：运行完整分析"""
    print("="*70)
    print("开始分析对话数据...")
    print("="*70)
    
    analyzer = ConversationAnalyzer("conversation_data.json")
    
    # 生成基础分析报告
    analyzer.generate_analysis_report("reports/analysis_report.txt")
    
    # 生成基础可视化图表
    analyzer.visualize_data("figures")
    
    # 生成高级分析（如果模块可用）
    try:
        from advanced_metrics import AdvancedMetricsAnalyzer
        print("\n正在生成高级评价指标...")
        advanced_analyzer = AdvancedMetricsAnalyzer("conversation_data.json")
        advanced_results = advanced_analyzer.generate_advanced_report()
        print("高级评价指标分析完成")
    except Exception as e:
        print(f"高级分析模块未加载: {e}")
    
    # 生成语义分析（如果模块可用）
    try:
        from semantic_analyzer import SemanticAnalyzer
        print("正在生成语义分析...")
        semantic_analyzer = SemanticAnalyzer("conversation_data.json")
        semantic_results = semantic_analyzer.generate_semantic_report()
        print("语义分析完成")
    except Exception as e:
        print(f"语义分析模块未加载: {e}")
    
    # 生成时间序列分析（如果模块可用）
    try:
        from time_series_analyzer import TimeSeriesAnalyzer
        print("正在生成时间序列分析...")
        ts_analyzer = TimeSeriesAnalyzer("conversation_data.json")
        ts_results = ts_analyzer.generate_timeseries_report()
        ts_analyzer.visualize_timeseries(".")
        print("时间序列分析完成")
    except Exception as e:
        print(f"时间序列分析模块未加载: {e}")
    
    print("\n" + "="*70)
    print("分析完成！")
    print("="*70)
    print("- 文本报告：reports/analysis_report.txt")
    print("- 基础可视化图表：figures/emotion_distribution.png, figures/message_count.png, figures/stance_evolution.png")
    print("- 时间序列图表：figures/stance_timeseries.png, figures/emotion_timeseries.png, figures/interaction_timeseries.png, figures/agent_activity_timeseries.png")


if __name__ == "__main__":
    main()
