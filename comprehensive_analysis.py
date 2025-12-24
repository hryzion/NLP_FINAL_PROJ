"""
AI Agent 群体对话系统 - 综合分析脚本
集成所有分析模块，生成完整的分析报告和可视化
"""

import os
import sys
from datetime import datetime

def check_dependencies():
    """检查依赖包"""
    required_packages = {
        'numpy': 'numpy',
        'matplotlib': 'matplotlib',
        'sklearn': 'scikit-learn',
    }
    
    missing = []
    for module, package in required_packages.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    
    if missing:
        print("缺少以下依赖包，部分功能可能无法使用：")
        for pkg in missing:
            print(f"  - {pkg}")
        print("\n安装命令：")
        print(f"  pip install {' '.join(missing)}")
        return False
    
    return True


def run_comprehensive_analysis(data_file: str = "conversation_data.json"):
    """运行综合分析"""
    print("="*70)
    print("AI Agent 群体对话系统 - 综合分析")
    print("="*70)
    print(f"数据文件：{data_file}")
    print(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 创建输出目录
    os.makedirs("reports", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    
    # 检查数据文件
    if not os.path.exists(data_file):
        print(f"错误：找不到数据文件 {data_file}")
        print("请先运行对话模拟生成数据")
        return
    
    # 检查依赖
    print("检查依赖包...")
    deps_ok = check_dependencies()
    print()
    
    # 1. 基础分析
    print("="*70)
    print("步骤 1/4: 基础数据分析")
    print("="*70)
    try:
        from data_analyzer import ConversationAnalyzer
        analyzer = ConversationAnalyzer(data_file)
        analyzer.generate_analysis_report("reports/analysis_report.txt")
        analyzer.visualize_data("figures")
        print("基础分析完成")
    except Exception as e:
        print(f"基础分析失败: {e}")
        return
    
    # 2. 高级评价指标
    print("\n" + "="*70)
    print("步骤 2/4: 高级评价指标分析")
    print("="*70)
    try:
        from advanced_metrics import AdvancedMetricsAnalyzer
        advanced_analyzer = AdvancedMetricsAnalyzer(data_file)
        advanced_results = advanced_analyzer.generate_advanced_report()
        
        # 保存高级指标报告
        with open("reports/advanced_metrics_report.txt", 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("高级评价指标分析报告\n")
            f.write("="*70 + "\n\n")
            
            # 观点相似度
            sim_data = advanced_results['viewpoint_similarity']
            f.write("【观点相似度】\n")
            f.write(f"平均相似度: {sim_data['average_similarity']:.3f}\n")
            if sim_data['most_similar']:
                f.write(f"最相似: {sim_data['most_similar']['agent1']} vs "
                       f"{sim_data['most_similar']['agent2']} "
                       f"(相似度: {sim_data['most_similar']['similarity']:.3f})\n")
            f.write("\n")
            
            # 影响力传播
            inf_data = advanced_results['influence_propagation']
            f.write("【影响力传播】\n")
            f.write(f"总回复链数: {inf_data['total_reply_chains']}\n")
            f.write("影响力排名:\n")
            for i, agent in enumerate(inf_data['top_influencers'], 1):
                f.write(f"  {i}. {agent['name']}: {agent['score']:.2f}\n")
            f.write("\n")
            
            # 对话质量
            qual_data = advanced_results['conversation_quality']
            f.write("【对话质量】\n")
            f.write(f"连贯性: {qual_data['coherence']:.3f}\n")
            f.write(f"相关性: {qual_data['relevance']:.3f}\n")
            f.write(f"多样性: {qual_data['diversity']:.3f}\n")
            f.write(f"参与度: {qual_data['engagement']:.3f}\n")
            f.write(f"总体质量: {qual_data['overall_quality']:.3f}\n")
            f.write("\n")
            
            # 观点极化
            pol_data = advanced_results['polarization']
            f.write("【观点极化】\n")
            f.write(f"极化指数: {pol_data['polarization_index']:.3f}\n")
            f.write(f"平均立场: {pol_data['average_stance']:.3f}\n")
            f.write("极端立场Agent:\n")
            for agent in pol_data['extreme_agents']:
                f.write(f"  - {agent['name']}: {agent['stance']} (分数: {agent['score']:.3f})\n")
            f.write("\n")
            
            # 网络中心性
            cent_data = advanced_results['network_centrality']
            f.write("【网络中心性】\n")
            f.write("中心性排名:\n")
            for i, agent in enumerate(cent_data['top_central_agents'], 1):
                f.write(f"  {i}. {agent['name']}: {agent['score']:.3f}\n")
        
        print("✓ 高级评价指标分析完成")
        print("  - 报告已保存到: reports/advanced_metrics_report.txt")
    except Exception as e:
        print(f"⚠ 高级评价指标分析跳过: {e}")
    
    # 3. 语义分析
    print("\n" + "="*70)
    print("步骤 3/4: 语义分析")
    print("="*70)
    try:
        from semantic_analyzer import SemanticAnalyzer
        semantic_analyzer = SemanticAnalyzer(data_file)
        semantic_results = semantic_analyzer.generate_semantic_report()
        
        # 保存语义分析报告
        with open("reports/semantic_analysis_report.txt", 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("语义分析报告\n")
            f.write("="*70 + "\n\n")
            
            # 关键词
            f.write("【关键词短语（Top 20）】\n")
            for phrase, score in semantic_results['key_phrases'][:20]:
                f.write(f"  {phrase}: {score:.3f}\n")
            f.write("\n")
            
            # 观点聚类
            if 'error' not in semantic_results['viewpoint_clusters']:
                f.write("【观点聚类】\n")
                for cluster in semantic_results['viewpoint_clusters']['clusters']:
                    f.write(f"\n聚类 {cluster['cluster_id']} (大小: {cluster['size']}):\n")
                    f.write(f"  代表文本: {cluster['representative_text']}\n")
                    f.write(f"  主要Agent: {list(cluster['agents'].keys())[:3]}\n")
                f.write("\n")
            
            # 主题提取
            if 'error' not in semantic_results['topics']:
                f.write("【主题提取】\n")
                for topic in semantic_results['topics']['topics']:
                    f.write(f"\n主题 {topic['topic_id']}:\n")
                    f.write(f"  关键词: {[kw[0] for kw in topic['keywords']]}\n")
                    f.write(f"  代表文本: {topic['representative_text']}\n")
                f.write("\n")
            
            # 语义多样性
            div_data = semantic_results['semantic_diversity']
            if 'diversity' in div_data:
                f.write("【语义多样性】\n")
                f.write(f"多样性指数: {div_data['diversity']:.3f}\n")
        
        print("语义分析完成")
        print("  - 报告已保存到: reports/semantic_analysis_report.txt")
    except Exception as e:
        print(f"语义分析跳过: {e}")
    
    # 4. 时间序列分析
    print("\n" + "="*70)
    print("步骤 4/4: 时间序列分析")
    print("="*70)
    try:
        from time_series_analyzer import TimeSeriesAnalyzer
        ts_analyzer = TimeSeriesAnalyzer(data_file)
        ts_results = ts_analyzer.generate_timeseries_report()
        ts_analyzer.visualize_timeseries("figures")
        
        # 保存时间序列报告
        with open("reports/timeseries_analysis_report.txt", 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("时间序列分析报告\n")
            f.write("="*70 + "\n\n")
            
            # 立场演化
            stance_ts = ts_results['stance_timeseries']
            f.write("【立场演化趋势】\n")
            f.write(f"支持趋势斜率: {stance_ts['support_trend']:.3f}\n")
            f.write(f"反对趋势斜率: {stance_ts['oppose_trend']:.3f}\n")
            f.write("\n")
            
            # 情绪波动
            emotion_ts = ts_results['emotion_timeseries']
            f.write("【情绪波动】\n")
            for emotion, volatility in emotion_ts['emotion_volatility'].items():
                f.write(f"  {emotion}: {volatility:.3f}\n")
            f.write("\n")
            
            # Agent活跃度趋势
            activity_ts = ts_results['agent_activity_timeseries']
            f.write("【Agent活跃度趋势】\n")
            sorted_trends = sorted(activity_ts['agent_trends'].items(), 
                                  key=lambda x: x[1]['trend'], reverse=True)
            for agent_id, trend_info in sorted_trends:
                f.write(f"  {trend_info['name']}: 趋势={trend_info['trend']:.3f}, "
                       f"总活跃度={trend_info['total_activity']}\n")
        
        print("时间序列分析完成")
        print("  - 报告已保存到: reports/timeseries_analysis_report.txt")
        print("  - 图表已生成: figures/stance_timeseries.png, figures/emotion_timeseries.png, "
              "figures/interaction_timeseries.png, figures/agent_activity_timeseries.png")
    except Exception as e:
        print(f"时间序列分析跳过: {e}")
    
    # 总结
    print("\n" + "="*70)
    print("综合分析完成！")
    print("="*70)
    print(f"结束时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print("生成的文件：")
    print("    分析报告（reports/ 文件夹）：")
    print("    - reports/analysis_report.txt (基础分析)")
    print("    - reports/advanced_metrics_report.txt (高级指标)")
    print("    - reports/semantic_analysis_report.txt (语义分析)")
    print("    - reports/timeseries_analysis_report.txt (时间序列)")
    print("\n  可视化图表（figures/ 文件夹）：")
    print("    - figures/emotion_distribution.png")
    print("    - figures/message_count.png")
    print("    - figures/stance_evolution.png")
    print("    - figures/stance_timeseries.png")
    print("    - figures/emotion_timeseries.png")
    print("    - figures/interaction_timeseries.png")
    print("    - figures/agent_activity_timeseries.png")


if __name__ == "__main__":
    data_file = sys.argv[1] if len(sys.argv) > 1 else "conversation_data.json"
    run_comprehensive_analysis(data_file)


