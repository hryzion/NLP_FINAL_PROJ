"""
AI Agent 群体对话系统 - 实验对比模块
支持多组实验对比和统计分析
"""

import json
import os
from typing import List, Dict, Any, Optional
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


class ExperimentComparator:
    """实验对比分析器"""
    
    def __init__(self, experiment_dir: str = "experiments"):
        """初始化实验对比器"""
        self.experiment_dir = experiment_dir
        self.experiments = []
        # 如果目录不存在，创建
        if not os.path.exists(experiment_dir):
            os.makedirs(experiment_dir)
    
    def load_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """加载单个实验数据"""
        data_file = os.path.join(self.experiment_dir, experiment_id, "conversation_data.json")
        
        if not os.path.exists(data_file):
            return None
        
        with open(data_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return {
            'experiment_id': experiment_id,
            'data': data,
            'metadata': self._extract_metadata(data)
        }
    
    def _extract_metadata(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """提取实验元数据"""
        messages = data.get('messages', [])
        agents = data.get('agents', [])
        
        return {
            'topic': data.get('topic', ''),
            'total_messages': len(messages),
            'total_rounds': data.get('total_rounds', 0),
            'total_agents': len(agents),
            'date': data.get('date', datetime.now().isoformat())
        }
    
    def scan_experiments(self) -> List[str]:
        """扫描实验目录，返回所有实验ID"""
        if not os.path.exists(self.experiment_dir):
            return []
        
        experiment_ids = []
        for item in os.listdir(self.experiment_dir):
            item_path = os.path.join(self.experiment_dir, item)
            if os.path.isdir(item_path):
                data_file = os.path.join(item_path, "conversation_data.json")
                if os.path.exists(data_file):
                    experiment_ids.append(item)
        
        return experiment_ids
    
    def load_all_experiments(self) -> List[Dict[str, Any]]:
        """加载所有实验数据"""
        experiment_ids = self.scan_experiments()
        experiments = []
        
        for exp_id in experiment_ids:
            exp_data = self.load_experiment(exp_id)
            if exp_data:
                experiments.append(exp_data)
        
        self.experiments = experiments
        return experiments
    
    def calculate_basic_metrics(self, experiment: Dict[str, Any]) -> Dict[str, Any]:
        """计算实验的基本指标"""
        data = experiment['data']
        messages = data.get('messages', [])
        
        # 统计回复关系
        reply_count = sum(1 for msg in messages if msg.get('reply_to') is not None)
        total_messages = len(messages)
        
        # 统计Agent活跃度
        agent_counts = defaultdict(int)
        for msg in messages:
            agent_counts[msg['agent_id']] += 1
        
        active_agents = len([aid for aid, count in agent_counts.items() if count >= 3])
        
        return {
            'total_messages': total_messages,
            'total_rounds': data.get('total_rounds', 0),
            'reply_ratio': reply_count / total_messages if total_messages > 0 else 0.0,
            'active_agents': active_agents,
            'total_agents': len(data.get('agents', [])),
            'avg_messages_per_round': total_messages / max(data.get('total_rounds', 1), 1)
        }
    
    def compare_experiments(self, metric_name: str) -> Dict[str, Any]:
        """对比多个实验的指定指标"""
        if not self.experiments:
            self.load_all_experiments()
        
        if not self.experiments:
            return {'error': '没有找到实验数据'}
        
        comparison_data = []
        for exp in self.experiments:
            metrics = self.calculate_basic_metrics(exp)
            comparison_data.append({
                'experiment_id': exp['experiment_id'],
                'topic': exp['metadata']['topic'],
                'value': metrics.get(metric_name, 0.0)
            })
        
        # 计算统计量
        values = [item['value'] for item in comparison_data]
        
        return {
            'metric_name': metric_name,
            'experiments': comparison_data,
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'median': float(np.median(values))
        }
    
    def generate_comparison_report(self) -> str:
        """生成对比分析报告"""
        if not self.experiments:
            self.load_all_experiments()
        
        if not self.experiments:
            return "未找到实验数据"
        
        report = []
        report.append("=" * 70)
        report.append("多组实验对比分析报告")
        report.append("=" * 70)
        report.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"实验数量：{len(self.experiments)}\n")
        
        # 列出所有实验
        report.append("【实验列表】")
        for i, exp in enumerate(self.experiments, 1):
            meta = exp['metadata']
            report.append(f"{i}. {exp['experiment_id']}")
            report.append(f"   主题：{meta['topic']}")
            report.append(f"   消息数：{meta['total_messages']}, "
                         f"轮次：{meta['total_rounds']}, "
                         f"Agent数：{meta['total_agents']}")
        
        # 对比各项指标
        metrics_to_compare = [
            'total_messages',
            'total_rounds',
            'reply_ratio',
            'active_agents',
            'avg_messages_per_round'
        ]
        
        report.append("\n" + "=" * 70)
        report.append("指标对比")
        report.append("=" * 70)
        
        for metric in metrics_to_compare:
            comparison = self.compare_experiments(metric)
            if 'error' not in comparison:
                report.append(f"\n【{metric}】")
                report.append(f"  平均值：{comparison['mean']:.2f}")
                report.append(f"  标准差：{comparison['std']:.2f}")
                report.append(f"  范围：[{comparison['min']:.2f}, {comparison['max']:.2f}]")
                report.append(f"  中位数：{comparison['median']:.2f}")
        
        # 实验排名
        report.append("\n" + "=" * 70)
        report.append("实验排名（按总消息数）")
        report.append("=" * 70)
        
        experiments_with_metrics = []
        for exp in self.experiments:
            metrics = self.calculate_basic_metrics(exp)
            experiments_with_metrics.append({
                'id': exp['experiment_id'],
                'topic': exp['metadata']['topic'],
                'metrics': metrics
            })
        
        experiments_with_metrics.sort(key=lambda x: x['metrics']['total_messages'], reverse=True)
        
        for i, exp in enumerate(experiments_with_metrics, 1):
            report.append(f"\n{i}. {exp['id']}")
            report.append(f"   主题：{exp['topic']}")
            report.append(f"   消息数：{exp['metrics']['total_messages']}")
            report.append(f"   回复比例：{exp['metrics']['reply_ratio']:.2%}")
            report.append(f"   活跃Agent：{exp['metrics']['active_agents']}/{exp['metrics']['total_agents']}")
        
        return "\n".join(report)
    
    def visualize_comparison(self, output_dir: str = "figures"):
        """可视化对比结果"""
        import os
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        if not self.experiments:
            self.load_all_experiments()
        
        if not self.experiments:
            print("没有实验数据可对比")
            return
        
        # 准备数据
        experiment_ids = [exp['experiment_id'] for exp in self.experiments]
        metrics_data = {}
        
        metrics_to_plot = ['total_messages', 'reply_ratio', 'active_agents']
        
        for metric in metrics_to_plot:
            comparison = self.compare_experiments(metric)
            if 'error' not in comparison:
                metrics_data[metric] = [item['value'] for item in comparison['experiments']]
        
        # 绘制对比图
        fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(15, 5))
        
        if len(metrics_to_plot) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics_to_plot):
            if metric in metrics_data:
                ax = axes[i]
                values = metrics_data[metric]
                ax.bar(range(len(experiment_ids)), values, alpha=0.7)
                ax.set_xlabel('实验')
                ax.set_ylabel(metric)
                ax.set_title(f'{metric} 对比')
                ax.set_xticks(range(len(experiment_ids)))
                ax.set_xticklabels(experiment_ids, rotation=45, ha='right')
                ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/experiment_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"对比图表已保存到 {output_dir}/experiment_comparison.png")
    
    def save_experiment(self, experiment_id: str, conversation_data: Dict[str, Any]):
        """保存实验数据到指定目录"""
        exp_dir = os.path.join(self.experiment_dir, experiment_id)
        os.makedirs(exp_dir, exist_ok=True)
        
        data_file = os.path.join(exp_dir, "conversation_data.json")
        with open(data_file, 'w', encoding='utf-8') as f:
            json.dump(conversation_data, f, ensure_ascii=False, indent=2)
        
        print(f"实验数据已保存到 {data_file}")


if __name__ == "__main__":
    comparator = ExperimentComparator()
    
    # 扫描并加载所有实验
    experiments = comparator.load_all_experiments()
    
    if experiments:
        print(f"找到 {len(experiments)} 个实验")
        
        # 生成对比报告
        report = comparator.generate_comparison_report()
        print("\n" + report)
        
        # 生成可视化
        comparator.visualize_comparison("figures")
    else:
        print("未找到实验数据")
        print("提示：将实验数据保存到 experiments/ 目录下，每个实验一个子目录")


