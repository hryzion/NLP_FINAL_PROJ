"""
AI Agent 群体对话系统 - 语义分析模块
使用NLP技术进行观点聚类、主题提取和语义相似度分析
"""

import json
import re
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
import warnings
warnings.filterwarnings('ignore')


class SemanticAnalyzer:
    """语义分析器"""
    
    def __init__(self, data_file: str = "conversation_data.json"):
        """加载对话数据"""
        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.messages = self.data['messages']
        self.agents = {agent['agent_id']: agent for agent in self.data['agents']}
        self.topic = self.data['topic']
        
        # 构建需要过滤的词汇列表
        self._build_filter_words()
        
        # 预处理文本
        self.processed_texts = self._preprocess_texts()
    
    def _build_filter_words(self):
        """构建需要过滤的词汇列表（称呼、人名、停用词等）"""
        # 获取所有Agent的名字
        agent_names = [agent['name'] for agent in self.agents.values()]
        
        # 常见称呼和无关词汇
        common_titles = [
            '医生', '女士', '先生', '教授', '老师', '校长', '处长', '工程师',
            '博士', '主任', '经理', '家长', '患者', '家属', '主持人', '调解员',
            '回复', '回应', '认为', '觉得', '可以', '应该', '需要', '这个',
            '那个', '什么', '怎么', '如何', '为什么', '但是', '然而', '不过'
        ]
        
        # 中文停用词（常见单字和双字停用词）
        stopwords = [
            # 单字停用词
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没', '看', '好',
            '自', '这', '那', '但', '而', '且', '或', '者', '还', '又', '对', '从',
            '为', '以', '及', '与', '其', '所', '可', '能', '如', '若', '因', '被',
            '把', '让', '使', '由', '向', '往', '来', '去', '出', '进', '过', '回',
            '开', '关', '起', '下', '前', '后', '左', '右', '中', '内', '外', '间',
            '里', '边', '面', '方', '位', '时', '候', '刻', '分', '秒', '年', '月',
            '日', '天', '周', '季', '度',
            # 双字停用词
            '这个', '那个', '这些', '那些', '这样', '那样', '这里', '那里',
            '如果', '因为', '所以', '但是', '然而', '不过', '虽然', '尽管',
            '而且', '并且', '或者', '还是',
            '可以', '应该', '必须', '需要', '想要', '希望', '愿意',
            '认为', '觉得', '以为', '相信', '知道', '了解', '明白',
            '进行', '开始', '结束', '完成', '实现', '达到', '获得',
            '问题', '情况', '事情', '方面', '时候', '地方', '方法',
            '非常', '特别', '十分', '相当', '比较', '更加', '最',
            '什么', '怎么', '如何', '为什么', '哪里', '哪个', '哪些',
            '我们', '你们', '他们', '她们', '它们', '自己', '大家',
            '回复', '回应', '回答', '说明', '解释', '表示', '指出',
            '关于', '对于', '至于', '根据', '按照', '依据',
            '通过', '经过', '由于', '因此', '于是',
            '首先', '其次', '然后', '最后', '总之',
            '一定', '可能', '也许', '大概', '似乎', '好像', '仿佛',
            '已经', '正在', '将要', '即将', '马上', '立刻', '立即',
            '或者', '要么', '不是', '就是', '而是',
            '只有', '只要', '除非', '除了',
            '即使', '哪怕', '就算', '纵然', '纵使',
            '鉴于', '基于',
            '因而', '从而', '故',
            '可是', '只是',
            '同时', '另外', '此外', '还有',
            '假如', '倘若', '要是', '若',
            '那么', '那样', '这样', '如此', '这般',
            '肯定', '必然', '必定', '应当',
            '或许', '大约', '估计', '预计',
            '极其', '较为',
            '更', '很', '太', '挺',
        ]
        
        # 合并所有需要过滤的词
        self.filter_words = set(agent_names + common_titles + stopwords)
        
        # 提取名字中的单个字符（用于过滤包含人名的短语）
        self.name_chars = set()
        for name in agent_names:
            self.name_chars.update(list(name))
        
        # 单字停用词集合（用于快速检查）
        self.single_char_stopwords = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没', '看', '好',
            '自', '这', '那', '但', '而', '且', '或', '者', '还', '又', '对', '从',
            '为', '以', '及', '与', '其', '所', '可', '能', '如', '若', '因', '被',
            '把', '让', '使', '由', '向', '往', '来', '去', '出', '进', '过', '回',
            '开', '关', '起', '下', '来', '去', '上', '下', '前', '后', '左', '右',
            '中', '内', '外', '间', '里', '边', '面', '方', '向', '位', '时', '候',
            '刻', '分', '秒', '年', '月', '日', '天', '周', '季', '度'
        }
    
    def _preprocess_texts(self) -> List[str]:
        """预处理文本（简单分词和清理，移除称呼、人名和停用词）"""
        processed = []
        for msg in self.messages:
            text = msg['content']
            
            # 移除Agent名字、称呼和停用词（按长度从长到短，避免短词被长词包含）
            sorted_filter_words = sorted(self.filter_words, key=len, reverse=True)
            for word in sorted_filter_words:
                text = text.replace(word, ' ')
            
            # 移除单字停用词（在移除长词后）
            for char in self.single_char_stopwords:
                text = text.replace(char, ' ')
            
            # 移除标点，保留中文和数字
            text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text)
            
            # 移除多余空格
            text = ' '.join(text.split())
            
            processed.append(text)
        return processed
    
    def extract_key_phrases(self, top_n: int = 20) -> List[Tuple[str, float]]:
        """提取关键词短语（基于TF-IDF），过滤掉称呼和人名"""
        if not self.processed_texts:
            return []
        
        try:
            # 使用字符级n-gram（2-3字符）
            vectorizer = TfidfVectorizer(
                analyzer='char',
                ngram_range=(2, 3),
                max_features=200,  # 增加候选数量，以便过滤后有足够的关键词
                min_df=2
            )
            
            tfidf_matrix = vectorizer.fit_transform(self.processed_texts)
            feature_names = vectorizer.get_feature_names_out()
            
            # 计算平均TF-IDF分数
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # 获取所有候选关键词并过滤
            all_candidates = [
                (feature_names[i], float(mean_scores[i]))
                for i in range(len(feature_names))
            ]
            
            # 过滤掉包含称呼、人名、停用词或无关词汇的关键词
            filtered_phrases = []
            for phrase, score in all_candidates:
                # 检查是否包含需要过滤的词
                should_filter = False
                
                # 检查是否完全由单字停用词组成
                if len(phrase) <= 2:
                    if all(char in self.single_char_stopwords for char in phrase):
                        should_filter = True
                
                # 检查是否包含完整的人名、称呼或停用词
                if not should_filter:
                    for word in self.filter_words:
                        if word in phrase:
                            should_filter = True
                            break
                
                # 检查是否主要由人名字符组成（如果短语中超过50%的字符是人名字符）
                if not should_filter and len(phrase) > 0:
                    name_char_ratio = sum(1 for char in phrase if char in self.name_chars) / len(phrase)
                    if name_char_ratio > 0.5:
                        should_filter = True
                
                # 检查是否主要由停用字符组成（如果短语中超过60%的字符是停用字符）
                if not should_filter and len(phrase) > 0:
                    stop_char_ratio = sum(1 for char in phrase if char in self.single_char_stopwords) / len(phrase)
                    if stop_char_ratio > 0.6:
                        should_filter = True
                
                # 过滤掉太短或没有意义的短语（少于2个有效字符）
                if not should_filter and len(phrase) > 0:
                    valid_chars = sum(1 for char in phrase if char not in self.single_char_stopwords)
                    if valid_chars < 2:
                        should_filter = True
                
                if not should_filter and score > 0:
                    filtered_phrases.append((phrase, score))
            
            # 按分数排序并取top_n
            filtered_phrases.sort(key=lambda x: x[1], reverse=True)
            key_phrases = filtered_phrases[:top_n]
            
            return key_phrases
        except Exception as e:
            print(f"关键词提取失败: {e}")
            return []
    
    def cluster_viewpoints(self, n_clusters: int = 3) -> Dict[str, Any]:
        """对观点进行聚类分析"""
        if len(self.processed_texts) < n_clusters:
            return {'error': '消息数量不足以进行聚类'}
        
        try:
            # TF-IDF向量化
            vectorizer = TfidfVectorizer(
                analyzer='char',
                ngram_range=(2, 3),
                max_features=50,
                min_df=1
            )
            
            tfidf_matrix = vectorizer.fit_transform(self.processed_texts)
            
            # K-means聚类
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(tfidf_matrix)
            
            # 分析每个聚类
            cluster_info = []
            for i in range(n_clusters):
                cluster_messages = [self.messages[j] for j in range(len(self.messages)) 
                                   if clusters[j] == i]
                cluster_agents = Counter(msg['agent_id'] for msg in cluster_messages)
                
                # 提取该聚类的代表性文本
                cluster_texts = [self.processed_texts[j] for j in range(len(self.messages)) 
                                if clusters[j] == i]
                if cluster_texts:
                    # 找到中心点附近的文本作为代表
                    center = kmeans.cluster_centers_[i]
                    distances = np.linalg.norm(tfidf_matrix[clusters == i].toarray() - center, axis=1)
                    representative_idx = np.argmin(distances)
                    representative_text = cluster_messages[representative_idx]['content'][:100]
                else:
                    representative_text = ""
                
                cluster_info.append({
                    'cluster_id': i,
                    'size': len(cluster_messages),
                    'agents': {self.agents[aid]['name']: count 
                              for aid, count in cluster_agents.items()},
                    'representative_text': representative_text + '...'
                })
            
            return {
                'n_clusters': n_clusters,
                'clusters': cluster_info,
                'cluster_labels': clusters.tolist()
            }
        except Exception as e:
            print(f"聚类分析失败: {e}")
            return {'error': str(e)}
    
    def extract_topics(self, n_topics: int = 3, n_words: int = 5) -> Dict[str, Any]:
        """使用LDA提取主题"""
        if len(self.processed_texts) < n_topics:
            return {'error': '消息数量不足以进行主题提取'}
        
        try:
            # TF-IDF向量化
            vectorizer = TfidfVectorizer(
                analyzer='char',
                ngram_range=(2, 3),
                max_features=100,
                min_df=1
            )
            
            tfidf_matrix = vectorizer.fit_transform(self.processed_texts)
            feature_names = vectorizer.get_feature_names_out()
            
            # LDA主题模型
            lda = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42,
                max_iter=10
            )
            lda.fit(tfidf_matrix)
            
            # 提取每个主题的关键词（过滤掉称呼和人名）
            topics = []
            for topic_idx, topic in enumerate(lda.components_):
                # 获取所有候选关键词
                all_candidates = [
                    (feature_names[i], float(topic[i]))
                    for i in range(len(feature_names))
                ]
                
                # 过滤掉包含称呼、人名或停用词的关键词
                filtered_keywords = []
                for phrase, score in all_candidates:
                    should_filter = False
                    
                    # 检查是否完全由单字停用词组成
                    if len(phrase) <= 2:
                        if all(char in self.single_char_stopwords for char in phrase):
                            should_filter = True
                    
                    # 检查是否包含完整的人名、称呼或停用词
                    if not should_filter:
                        for word in self.filter_words:
                            if word in phrase:
                                should_filter = True
                                break
                    
                    # 检查是否主要由停用字符组成
                    if not should_filter and len(phrase) > 0:
                        stop_char_ratio = sum(1 for char in phrase if char in self.single_char_stopwords) / len(phrase)
                        if stop_char_ratio > 0.6:
                            should_filter = True
                    
                    # 过滤掉太短的短语
                    if not should_filter and len(phrase) > 0:
                        valid_chars = sum(1 for char in phrase if char not in self.single_char_stopwords)
                        if valid_chars < 2:
                            should_filter = True
                    
                    if not should_filter and score > 0:
                        filtered_keywords.append((phrase, score))
                
                # 排序并取top n_words
                filtered_keywords.sort(key=lambda x: x[1], reverse=True)
                top_words = filtered_keywords[:n_words]
                
                # 计算该主题在消息中的分布
                topic_dist = lda.transform(tfidf_matrix)[:, topic_idx]
                top_message_idx = np.argmax(topic_dist)
                representative_text = self.messages[top_message_idx]['content'][:100]
                
                topics.append({
                    'topic_id': topic_idx,
                    'keywords': top_words,
                    'representative_text': representative_text + '...',
                    'avg_weight': float(np.mean(topic_dist))
                })
            
            return {
                'n_topics': n_topics,
                'topics': topics
            }
        except Exception as e:
            print(f"主题提取失败: {e}")
            return {'error': str(e)}
    
    def analyze_semantic_evolution(self) -> Dict[str, Any]:
        """分析语义演化（按轮次），过滤掉称呼和人名"""
        # 按轮次分组消息
        messages_by_round = defaultdict(list)
        for msg in self.messages:
            messages_by_round[msg['round_num']].append(msg)
        
        # 计算每轮的关键词
        round_keywords = {}
        for round_num in sorted(messages_by_round.keys()):
            round_messages = messages_by_round[round_num]
            # 预处理：移除称呼和人名
            round_texts = []
            for msg in round_messages:
                text = msg['content']
                for word in self.filter_words:
                    text = text.replace(word, ' ')
                text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text)
                text = ' '.join(text.split())
                if text.strip():
                    round_texts.append(text)
            
            if round_texts:
                try:
                    vectorizer = TfidfVectorizer(
                        analyzer='char',
                        ngram_range=(2, 3),
                        max_features=20,  # 增加候选数量
                        min_df=1
                    )
                    tfidf_matrix = vectorizer.fit_transform(round_texts)
                    feature_names = vectorizer.get_feature_names_out()
                    
                    mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
                    
                    # 获取所有候选并过滤
                    all_candidates = [
                        (feature_names[i], float(mean_scores[i]))
                        for i in range(len(feature_names))
                    ]
                    
                    # 过滤（使用与关键词提取相同的过滤逻辑）
                    filtered_keywords = []
                    for phrase, score in all_candidates:
                        should_filter = False
                        
                        # 检查是否完全由单字停用词组成
                        if len(phrase) <= 2:
                            if all(char in self.single_char_stopwords for char in phrase):
                                should_filter = True
                        
                        # 检查是否包含完整的人名、称呼或停用词
                        if not should_filter:
                            for word in self.filter_words:
                                if word in phrase:
                                    should_filter = True
                                    break
                        
                        # 检查是否主要由停用字符组成
                        if not should_filter and len(phrase) > 0:
                            stop_char_ratio = sum(1 for char in phrase if char in self.single_char_stopwords) / len(phrase)
                            if stop_char_ratio > 0.6:
                                should_filter = True
                        
                        # 过滤掉太短的短语
                        if not should_filter and len(phrase) > 0:
                            valid_chars = sum(1 for char in phrase if char not in self.single_char_stopwords)
                            if valid_chars < 2:
                                should_filter = True
                        
                        if not should_filter and score > 0:
                            filtered_keywords.append((phrase, score))
                    
                    # 排序并取top 5
                    filtered_keywords.sort(key=lambda x: x[1], reverse=True)
                    keywords = [phrase for phrase, _ in filtered_keywords[:5]]
                    
                    round_keywords[round_num] = {
                        'keywords': keywords,
                        'message_count': len(round_messages)
                    }
                except:
                    round_keywords[round_num] = {
                        'keywords': [],
                        'message_count': len(round_messages)
                    }
        
        return {
            'round_keywords': round_keywords,
            'total_rounds': len(round_keywords)
        }
    
    def calculate_semantic_diversity(self) -> Dict[str, Any]:
        """计算语义多样性指标"""
        if not self.processed_texts:
            return {'diversity': 0.0}
        
        try:
            # 使用TF-IDF计算文档相似度
            vectorizer = TfidfVectorizer(
                analyzer='char',
                ngram_range=(2, 3),
                max_features=50,
                min_df=1
            )
            
            tfidf_matrix = vectorizer.fit_transform(self.processed_texts)
            
            # 计算文档间的平均余弦相似度
            from sklearn.metrics.pairwise import cosine_similarity
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            # 多样性 = 1 - 平均相似度
            # 排除对角线（自己与自己的相似度）
            mask = np.ones_like(similarity_matrix, dtype=bool)
            np.fill_diagonal(mask, False)
            avg_similarity = np.mean(similarity_matrix[mask])
            
            diversity = 1.0 - avg_similarity
            
            return {
                'diversity': float(diversity),
                'avg_similarity': float(avg_similarity),
                'total_documents': len(self.processed_texts)
            }
        except Exception as e:
            print(f"语义多样性计算失败: {e}")
            return {'diversity': 0.0, 'error': str(e)}
    
    def generate_semantic_report(self) -> Dict[str, Any]:
        """生成语义分析报告"""
        print("正在进行语义分析...")
        
        results = {
            'key_phrases': self.extract_key_phrases(),
            'viewpoint_clusters': self.cluster_viewpoints(),
            'topics': self.extract_topics(),
            'semantic_evolution': self.analyze_semantic_evolution(),
            'semantic_diversity': self.calculate_semantic_diversity()
        }
        
        return results


if __name__ == "__main__":
    analyzer = SemanticAnalyzer()
    results = analyzer.generate_semantic_report()
    
    print("\n" + "="*70)
    print("语义分析结果")
    print("="*70)
    
    print("\n【关键词短语】")
    for phrase, score in results['key_phrases'][:10]:
        print(f"  {phrase}: {score:.3f}")
    
    print("\n【观点聚类】")
    if 'error' not in results['viewpoint_clusters']:
        for cluster in results['viewpoint_clusters']['clusters']:
            print(f"\n聚类 {cluster['cluster_id']} (大小: {cluster['size']}):")
            print(f"  代表文本: {cluster['representative_text']}")
            print(f"  主要Agent: {list(cluster['agents'].keys())[:3]}")
    
    print("\n【主题提取】")
    if 'error' not in results['topics']:
        for topic in results['topics']['topics']:
            print(f"\n主题 {topic['topic_id']}:")
            print(f"  关键词: {[kw[0] for kw in topic['keywords']]}")
            print(f"  代表文本: {topic['representative_text']}")
    
    print("\n【语义多样性】")
    print(f"多样性指数: {results['semantic_diversity'].get('diversity', 0.0):.3f}")

