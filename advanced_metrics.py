"""
AI Agent 群体对话系统 - 高级评价指标模块
提供更深入的分析指标：文本相似度、影响力传播、对话质量等
"""

import json
import re
import math
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple, Set
import numpy as np


class AdvancedMetricsAnalyzer:
    """高级指标分析器"""
    
    def __init__(self, data_file: str = "conversation_data.json"):
        """加载对话数据"""
        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.messages = self.data['messages']
        self.agents = {agent['agent_id']: agent for agent in self.data['agents']}
        self.topic = self.data['topic']
        
        # 构建消息索引
        self.message_dict = {msg['message_id']: msg for msg in self.messages}
        self.agent_messages = defaultdict(list)
        for msg in self.messages:
            self.agent_messages[msg['agent_id']].append(msg)
    
    def calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算两段文本的相似度（基于词汇重叠）"""
        # 提取关键词（去除停用词）
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', 
                     '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', 
                     '自己', '这', '那', '可以', '能', '应该', '如果', '因为', '所以', '但是', 
                     '虽然', '然而', '而且', '或者', '还是', '还是', '还是', '还是'}
        
        def extract_keywords(text: str) -> Set[str]:
            # 简单分词（按字符和常见词）
            words = re.findall(r'[\u4e00-\u9fa5]+', text)
            return {w for w in words if len(w) >= 2 and w not in stop_words}
        
        keywords1 = extract_keywords(text1)
        keywords2 = extract_keywords(text2)
        
        if not keywords1 or not keywords2:
            return 0.0
        
        # Jaccard相似度
        intersection = len(keywords1 & keywords2)
        union = len(keywords1 | keywords2)
        
        return intersection / union if union > 0 else 0.0
    
    def analyze_viewpoint_similarity(self) -> Dict[str, Any]:
        """分析观点相似度矩阵"""
        # 计算每个Agent的平均观点向量（排除moderator）
        agent_viewpoints = {}
        
        for agent_id in self.agents.keys():
            if agent_id == 'moderator':
                continue  # 跳过moderator
            messages = self.agent_messages.get(agent_id, [])
            if not messages:
                continue
            
            # 合并所有消息内容
            all_content = ' '.join([msg['content'] for msg in messages])
            agent_viewpoints[agent_id] = all_content
        
        # 计算相似度矩阵
        agent_ids = list(agent_viewpoints.keys())
        similarity_matrix = {}
        similarity_pairs = []
        
        for i, agent1 in enumerate(agent_ids):
            for agent2 in agent_ids[i+1:]:
                if agent1 not in self.agents or agent2 not in self.agents:
                    continue
                similarity = self.calculate_text_similarity(
                    agent_viewpoints[agent1],
                    agent_viewpoints[agent2]
                )
                similarity_matrix[(agent1, agent2)] = similarity
                similarity_pairs.append({
                    'agent1': self.agents[agent1]['name'],
                    'agent2': self.agents[agent2]['name'],
                    'similarity': similarity
                })
        
        # 找出最相似和最不相似的Agent对
        similarity_pairs.sort(key=lambda x: x['similarity'], reverse=True)
        
        return {
            'similarity_matrix': similarity_matrix,
            'similarity_pairs': similarity_pairs,
            'most_similar': similarity_pairs[0] if similarity_pairs else None,
            'most_different': similarity_pairs[-1] if similarity_pairs else None,
            'average_similarity': np.mean([p['similarity'] for p in similarity_pairs]) if similarity_pairs else 0.0
        }
    
    def analyze_influence_propagation(self) -> Dict[str, Any]:
        """分析影响力传播路径"""
        # 构建回复链
        reply_chains = []
        influence_map = defaultdict(lambda: {'influenced': 0, 'influenced_by': 0})
        
        for msg in self.messages:
            if msg['reply_to'] is not None:
                original_msg = self.message_dict.get(msg['reply_to'])
                if original_msg:
                    from_agent = original_msg['agent_id']
                    to_agent = msg['agent_id']
                    
                    # 只统计在agents列表中的agent（排除moderator）
                    if from_agent in self.agents and to_agent in self.agents:
                        if from_agent != 'moderator' and to_agent != 'moderator':
                            # 记录影响力关系
                            influence_map[from_agent]['influenced'] += 1
                            influence_map[to_agent]['influenced_by'] += 1
                            
                            # 构建回复链
                            reply_chains.append({
                                'from': self.agents[from_agent]['name'],
                                'to': self.agents[to_agent]['name'],
                                'round': msg['round_num'],
                                'original_content': original_msg['content'][:50] + '...',
                                'reply_content': msg['content'][:50] + '...'
                            })
        
        # 计算影响力分数（排除moderator）
        influence_scores = {}
        for agent_id in self.agents.keys():
            if agent_id == 'moderator':
                continue
            data = influence_map[agent_id]
            # 影响力 = 影响他人次数 * 2 - 被影响次数 * 0.5
            score = data['influenced'] * 2 - data['influenced_by'] * 0.5
            influence_scores[agent_id] = {
                'score': score,
                'influenced_count': data['influenced'],
                'influenced_by_count': data['influenced_by'],
                'name': self.agents[agent_id]['name']
            }
        
        # 排序
        sorted_influence = sorted(influence_scores.items(), 
                                 key=lambda x: x[1]['score'], 
                                 reverse=True)
        
        return {
            'influence_scores': dict(influence_scores),
            'top_influencers': [{'name': self.agents[aid]['name'], 
                                'score': data['score']} 
                               for aid, data in sorted_influence[:3] if aid in self.agents],
            'reply_chains': reply_chains[:10],  # 前10条回复链
            'total_reply_chains': len(reply_chains)
        }
    
    def analyze_conversation_quality(self) -> Dict[str, Any]:
        """分析对话质量指标"""
        quality_metrics = {
            'coherence': 0.0,  # 连贯性
            'relevance': 0.0,  # 相关性
            'diversity': 0.0,   # 多样性
            'engagement': 0.0  # 参与度
        }
        
        # 1. 连贯性：基于回复关系的比例
        total_messages = len(self.messages)
        reply_messages = sum(1 for msg in self.messages if msg['reply_to'] is not None)
        quality_metrics['coherence'] = reply_messages / total_messages if total_messages > 0 else 0.0
        
        # 2. 相关性：消息中包含主题关键词的比例
        topic_keywords = set(re.findall(r'[\u4e00-\u9fa5]{2,}', self.topic))
        relevant_count = 0
        for msg in self.messages:
            content_keywords = set(re.findall(r'[\u4e00-\u9fa5]{2,}', msg['content']))
            if content_keywords & topic_keywords:
                relevant_count += 1
        quality_metrics['relevance'] = relevant_count / total_messages if total_messages > 0 else 0.0
        
        # 3. 多样性：不同Agent发言的分布熵
        agent_counts = Counter(msg['agent_id'] for msg in self.messages)
        if len(agent_counts) > 1:
            probs = [count / total_messages for count in agent_counts.values()]
            entropy = -sum(p * math.log2(p) for p in probs if p > 0)
            max_entropy = math.log2(len(agent_counts))
            quality_metrics['diversity'] = entropy / max_entropy if max_entropy > 0 else 0.0
        else:
            quality_metrics['diversity'] = 0.0
        
        # 4. 参与度：活跃Agent比例
        active_agents = len([aid for aid, count in agent_counts.items() if count >= 3])
        total_agents = len(self.agents)
        quality_metrics['engagement'] = active_agents / total_agents if total_agents > 0 else 0.0
        
        # 计算总体质量分数
        overall_quality = np.mean(list(quality_metrics.values()))
        
        return {
            **quality_metrics,
            'overall_quality': overall_quality,
            'total_messages': total_messages,
            'active_agents': active_agents,
            'total_agents': total_agents
        }
    
    def analyze_polarization(self) -> Dict[str, Any]:
        """分析观点极化程度"""
        # 定义支持/反对关键词
        support_keywords = ['支持', '赞同', '同意', '可行', '值得', '应该', '必须', '很好', '有效']
        oppose_keywords = ['反对', '不同意', '不可行', '不行', '担忧', '风险', '问题', '困难']
        
        # 统计每个Agent的立场倾向（排除moderator）
        agent_stances = {}
        for agent_id in self.agents.keys():
            if agent_id == 'moderator':
                continue
            messages = self.agent_messages.get(agent_id, [])
            support_count = 0
            oppose_count = 0
            
            for msg in messages:
                content = msg['content']
                support_count += sum(1 for kw in support_keywords if kw in content)
                oppose_count += sum(1 for kw in oppose_keywords if kw in content)
            
            total = support_count + oppose_count
            if total > 0:
                support_ratio = support_count / total
                stance_score = support_ratio * 2 - 1  # 映射到[-1, 1]，-1为反对，1为支持
            else:
                stance_score = 0.0  # 中立
            
            agent_stances[agent_id] = {
                'score': stance_score,
                'support_count': support_count,
                'oppose_count': oppose_count,
                'name': self.agents[agent_id]['name']
            }
        
        # 计算极化程度（标准差）
        stance_scores = [data['score'] for data in agent_stances.values()]
        if len(stance_scores) > 1:
            polarization = np.std(stance_scores)
        else:
            polarization = 0.0
        
        # 识别极端立场
        sorted_stances = sorted(agent_stances.items(), key=lambda x: abs(x[1]['score']), reverse=True)
        extreme_agents = [
            {'name': self.agents[aid]['name'], 
             'score': data['score'],
             'stance': '强支持' if data['score'] > 0.5 else '强反对' if data['score'] < -0.5 else '中立'}
            for aid, data in sorted_stances[:3] if aid in self.agents
        ]
        
        return {
            'polarization_index': polarization,
            'agent_stances': dict(agent_stances),
            'extreme_agents': extreme_agents,
            'average_stance': np.mean(stance_scores) if stance_scores else 0.0
        }
    
    def calculate_network_centrality(self) -> Dict[str, Any]:
        """计算网络中心性指标"""
        # 构建邻接矩阵（排除moderator）
        agent_ids = [aid for aid in self.agents.keys() if aid != 'moderator']
        agent_index = {aid: i for i, aid in enumerate(agent_ids)}
        
        # 度中心性（直接连接数）
        degree_centrality = defaultdict(int)
        
        # 介数中心性（简化版：作为中间节点的次数）
        betweenness_count = defaultdict(int)
        
        # 统计回复关系（只统计在agents列表中的agent）
        for msg in self.messages:
            if msg['reply_to'] is not None:
                original_msg = self.message_dict.get(msg['reply_to'])
                if original_msg:
                    from_agent = original_msg['agent_id']
                    to_agent = msg['agent_id']
                    
                    # 只统计在agents列表中的agent（排除moderator）
                    if from_agent in agent_ids and to_agent in agent_ids:
                        # 度中心性
                        degree_centrality[from_agent] += 1
                        degree_centrality[to_agent] += 1
        
        # 计算标准化度中心性
        max_degree = max(degree_centrality.values()) if degree_centrality else 1
        normalized_degree = {
            aid: count / max_degree 
            for aid, count in degree_centrality.items()
        }
        
        # 计算接近中心性（简化版：基于平均距离）
        # 这里简化为基于回复链长度
        closeness_scores = {}
        for agent_id in agent_ids:
            # 统计该Agent到其他Agent的平均回复距离
            distances = []
            for msg in self.messages:
                if msg['agent_id'] == agent_id and msg['reply_to']:
                    # 找到回复链长度
                    chain_length = 1
                    current_msg_id = msg['reply_to']
                    visited = {msg['message_id']}
                    
                    while current_msg_id and current_msg_id not in visited:
                        visited.add(current_msg_id)
                        prev_msg = self.message_dict.get(current_msg_id)
                        if prev_msg:
                            chain_length += 1
                            current_msg_id = prev_msg.get('reply_to')
                        else:
                            break
                    
                    distances.append(chain_length)
            
            if distances:
                avg_distance = np.mean(distances)
                closeness_scores[agent_id] = 1.0 / (1.0 + avg_distance)  # 距离越近，分数越高
            else:
                closeness_scores[agent_id] = 0.0
        
        # 综合中心性分数
        centrality_scores = {}
        for agent_id in agent_ids:
            if agent_id not in self.agents:
                continue
            degree = normalized_degree.get(agent_id, 0.0)
            closeness = closeness_scores.get(agent_id, 0.0)
            # 加权平均
            centrality_scores[agent_id] = {
                'degree': degree,
                'closeness': closeness,
                'combined': (degree * 0.6 + closeness * 0.4),
                'name': self.agents[agent_id]['name']
            }
        
        # 排序
        sorted_centrality = sorted(centrality_scores.items(), 
                                  key=lambda x: x[1]['combined'], 
                                  reverse=True)
        
        return {
            'centrality_scores': dict(centrality_scores),
            'top_central_agents': [
                {'name': self.agents[aid]['name'], 
                 'score': data['combined']}
                for aid, data in sorted_centrality[:3] if aid in self.agents
            ]
        }
    
    def generate_advanced_report(self) -> Dict[str, Any]:
        """生成高级分析报告"""
        print("正在计算高级评价指标...")
        
        results = {
            'viewpoint_similarity': self.analyze_viewpoint_similarity(),
            'influence_propagation': self.analyze_influence_propagation(),
            'conversation_quality': self.analyze_conversation_quality(),
            'polarization': self.analyze_polarization(),
            'network_centrality': self.calculate_network_centrality()
        }
        
        return results


if __name__ == "__main__":
    analyzer = AdvancedMetricsAnalyzer()
    results = analyzer.generate_advanced_report()
    
    print("\n" + "="*70)
    print("高级评价指标分析结果")
    print("="*70)
    
    print("\n【观点相似度】")
    sim_data = results['viewpoint_similarity']
    print(f"平均相似度: {sim_data['average_similarity']:.3f}")
    if sim_data['most_similar']:
        print(f"最相似: {sim_data['most_similar']['agent1']} vs {sim_data['most_similar']['agent2']} "
              f"(相似度: {sim_data['most_similar']['similarity']:.3f})")
    
    print("\n【影响力传播】")
    inf_data = results['influence_propagation']
    print(f"总回复链数: {inf_data['total_reply_chains']}")
    print("影响力排名:")
    for i, agent in enumerate(inf_data['top_influencers'], 1):
        print(f"  {i}. {agent['name']}: {agent['score']:.2f}")
    
    print("\n【对话质量】")
    qual_data = results['conversation_quality']
    print(f"连贯性: {qual_data['coherence']:.3f}")
    print(f"相关性: {qual_data['relevance']:.3f}")
    print(f"多样性: {qual_data['diversity']:.3f}")
    print(f"参与度: {qual_data['engagement']:.3f}")
    print(f"总体质量: {qual_data['overall_quality']:.3f}")
    
    print("\n【观点极化】")
    pol_data = results['polarization']
    print(f"极化指数: {pol_data['polarization_index']:.3f}")
    print(f"平均立场: {pol_data['average_stance']:.3f}")
    print("极端立场Agent:")
    for agent in pol_data['extreme_agents']:
        print(f"  - {agent['name']}: {agent['stance']} (分数: {agent['score']:.3f})")
    
    print("\n【网络中心性】")
    cent_data = results['network_centrality']
    print("中心性排名:")
    for i, agent in enumerate(cent_data['top_central_agents'], 1):
        print(f"  {i}. {agent['name']}: {agent['score']:.3f}")



