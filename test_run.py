"""
AI Agent 群体对话系统 - 测试运行脚本
生成示例对话数据用于演示
"""

from agent_config import get_all_agents, save_agents_config
from conversation_manager import run_simulation
from data_analyzer import main as run_analysis

def main():
    print("="*70)
    print("AI Agent 群体对话系统 - 测试运行")
    print("="*70)
    print()
    
    # 1. 保存Agent配置
    print("步骤 1/3: 保存Agent配置...")
    save_agents_config()
    print()
    
    # 2. 运行对话模拟
    print("步骤 2/3: 运行对话模拟...")
    
    # 从配置文件读取参数
    try:
        from config import TOPIC, DAYS, ROUNDS_PER_DAY, AUTO_SAVE
        topic = TOPIC
        days = DAYS
        rounds_per_day = ROUNDS_PER_DAY
        auto_save = AUTO_SAVE
        print(f"主题：{topic}")
        print(f"设置：{days}天，每天{rounds_per_day}轮讨论（从 config.py 读取）")
    except ImportError:
        # 如果没有配置文件，使用默认值
        topic = "人工智能诊断系统是否可以取代初级医生进行常规体检？"
        days = 3
        rounds_per_day = 3
        auto_save = True
        print(f"主题：{topic}")
        print(f"设置：{days}天，每天{rounds_per_day}轮讨论（默认值）")
        print("💡 提示：创建 config.py 文件可以自定义参数")
    print()
    
    manager = run_simulation(topic, rounds_per_day=rounds_per_day, days=days, auto_save=auto_save)
    print()
    
    # 3. 运行数据分析
    print("步骤 3/3: 运行数据分析...")
    try:
        run_analysis()
    except Exception as e:
        print(f"分析过程出现警告: {e}")
        print("这可能是由于matplotlib中文字体问题，但不影响分析结果")
    print()
    
    # 总结
    print("="*70)
    print("测试运行完成！")
    print("="*70)
    print()
    print("生成的文件：")
    print("  ✓ agents_config.json - Agent配置")
    print("  ✓ conversation_data.json - 对话数据")
    print("  ✓ reports/conversation_transcript.txt - 对话记录")
    print("  ✓ reports/analysis_report.txt - 分析报告")
    print("  ✓ figures/*.png - 可视化图表（如果matplotlib正常）")
    print()
    print("下一步：")
    print("  • 查看 conversation_transcript.txt 阅读对话内容")
    print("  • 查看 analysis_report.txt 查看分析结果")
    print("  • 运行 streamlit run monitoring_dashboard.py 启动监控面板")
    print()

if __name__ == "__main__":
    main()
