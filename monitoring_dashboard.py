"""
AI Agent 群体对话系统 - 实时监控面板
使用Streamlit实现Web界面，实时展示对话进展和数据分析
"""

import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from collections import defaultdict, Counter
import os


def load_conversation_data(filepath="conversation_data.json"):
    """加载对话数据"""
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_agent_name_map(cfg_path='agents_config.json'):
    """Load agent display name map from agents_config.json (prefer English names)."""
    try:
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
            name_map = {a['agent_id']: a.get('name', None) for a in cfg.get('agents', [])}
            if 'moderator' in cfg:
                mod = cfg['moderator']
                name_map[mod['agent_id']] = mod.get('name', name_map.get(mod['agent_id']))
            return name_map
    except Exception:
        return {}


def display_header():
    """显示页面标题"""
    st.set_page_config(page_title="AI Agent Conversation Monitor", layout="wide")
    st.title("🤖 AI Agent Conversation Monitor")
    st.markdown("---")


def display_overview(data):
    """显示概览信息"""
    st.header("📊 Conversation Overview")
    
    # 判断对话是否正在进行
    total_expected_messages = len(data['agents']) * (1 + data.get('total_days', 3) * 3)  # 初始轮 + 每天3轮
    is_complete = len(data['messages']) >= total_expected_messages * 0.8  # 80%以上认为完成
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Discussion Topic", data.get('topic', 'General'))

    with col2:
        st.metric("Participants", len(data['agents']))

    with col3:
        st.metric("Total Messages", len(data['messages']))

    with col4:
        st.metric("Current Round", data['total_rounds'])

    with col5:
        status = "✅ Complete" if is_complete else "🔄 In Progress"
        st.metric("Status", status)


def display_recent_messages(messages, num=10):
    """显示最近的对话消息"""
    st.header("💬 Recent Messages")
    
    recent = messages[-num:]
    
    name_map = st.session_state.get('name_map', {})
    for msg in reversed(recent):
        # 找到回复信息
        reply_info = ""
        if msg['reply_to'] is not None:
            replied_msg = next((m for m in messages if m['message_id'] == msg['reply_to']), None)
            if replied_msg:
                replied_display = name_map.get(replied_msg['agent_id'], replied_msg.get('agent_name', ''))
                reply_info = f" *(reply to {replied_display})*"
        
        # 根据agent_id设置不同颜色
        with st.container():
            display_name = name_map.get(msg['agent_id'], msg.get('agent_name', ''))
            st.markdown(f"**{display_name}**{reply_info}")
            st.markdown(f"> {msg['content']}")
            st.caption(f"Round {msg['round_num']} | {msg['timestamp']}")
            st.markdown("---")


def plot_message_distribution(messages, agents):
    """绘制消息分布图"""
    st.header("📈 Message Statistics")
    
    # 统计每个Agent的发言次数
    agent_msg_count = Counter(msg['agent_id'] for msg in messages)
    
    # 创建agent_id到name的映射（优先使用配置文件中的英文名）
    global_name_map = st.session_state.get('name_map', {})
    agent_id_to_name = {a['agent_id']: global_name_map.get(a['agent_id'], a['name']) for a in agents}
    
    # 创建DataFrame，安全地获取agent名称
    df = pd.DataFrame([
        {
            'Agent': agent_id_to_name.get(aid, f"UnknownAgent({aid})"),
            'Message Count': count
        }
        for aid, count in agent_msg_count.items()
    ])

    df = df.sort_values('Message Count', ascending=True)
    
    # 绘制横向条形图
    fig = px.bar(df, x='Message Count', y='Agent', orientation='h',
                 title='Message Count per Agent',
                 color='Message Count',
                 color_continuous_scale='Blues')
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


def plot_timeline(messages):
    """绘制时间线图"""
    st.header("⏱️ Conversation Timeline")
    
    # 按轮次统计消息数
    round_count = Counter(msg['round_num'] for msg in messages)
    
    df = pd.DataFrame([
        {'Round': round_num, 'Message Count': count}
        for round_num, count in sorted(round_count.items())
    ])

    fig = px.line(df, x='Round', y='Message Count',
                  title='Message Count per Round',
                  markers=True)
    
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)


def analyze_sentiment(messages):
    """简单的情感分析"""
    st.header("😊 Sentiment Analysis")
    
    positive_words = ['支持', '赞同', '同意', '好', '优秀', '有效', '成功', '希望']
    negative_words = ['反对', '担忧', '问题', '困难', '风险', '不行', '不好', '怀疑']
    
    sentiment_by_agent = defaultdict(lambda: {'积极': 0, '消极': 0, '中性': 0})
    
    for msg in messages:
        content = msg['content']
        agent_id = msg['agent_id']
        
        pos_count = sum(1 for word in positive_words if word in content)
        neg_count = sum(1 for word in negative_words if word in content)
        
        if pos_count > neg_count:
            sentiment_by_agent[agent_id]['积极'] += 1
        elif neg_count > pos_count:
            sentiment_by_agent[agent_id]['消极'] += 1
        else:
            sentiment_by_agent[agent_id]['中性'] += 1
    
    # 创建agent_id到name的映射
    global_name_map = st.session_state.get('name_map', {})
    agent_id_to_name = {a['agent_id']: global_name_map.get(a['agent_id'], a['name']) for a in st.session_state.data['agents']}

    # 创建DataFrame，map Chinese sentiment tags to English labels for display
    sentiment_label_map = {'积极': 'Positive', '消极': 'Negative', '中性': 'Neutral'}
    data_list = []
    for agent_id, sentiments in sentiment_by_agent.items():
        agent_name = agent_id_to_name.get(agent_id, f"UnknownAgent({agent_id})")
        for sentiment, count in sentiments.items():
            data_list.append({
                'Agent': agent_name,
                'Sentiment': sentiment_label_map.get(sentiment, sentiment),
                'Count': count
            })

    df = pd.DataFrame(data_list)

    fig = px.bar(df, x='Agent', y='Count', color='Sentiment',
                 title='Sentiment Distribution by Agent',
                 barmode='group',
                 color_discrete_map={'Positive': '#00CC96', 'Negative': '#EF553B', 'Neutral': '#636EFA'})
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


def plot_interaction_network(messages, agents):
    """绘制交互网络图"""
    st.header("🔗 Interaction Network")
    
    # 统计回复关系
    reply_pairs = []
    
    name_map = st.session_state.get('name_map', {})
    for msg in messages:
        if msg['reply_to'] is not None:
            replied_msg = next((m for m in messages if m['message_id'] == msg['reply_to']), None)
            if replied_msg:
                from_name = name_map.get(msg['agent_id'], msg.get('agent_name', msg.get('agent_id')))
                to_name = name_map.get(replied_msg['agent_id'], replied_msg.get('agent_name', replied_msg.get('agent_id')))
                reply_pairs.append((from_name, to_name))
    
    # 统计每对关系的次数
    pair_count = Counter(reply_pairs)
    
    if pair_count:
        # 创建网络图数据
        sources = []
        targets = []
        values = []
        
        for (from_agent, to_agent), count in pair_count.items():
            sources.append(from_agent)
            targets.append(to_agent)
            values.append(count)
        
        # 使用Sankey图展示
        all_nodes = list(set(sources + targets))
        node_dict = {name: i for i, name in enumerate(all_nodes)}
        
        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                label=all_nodes,
            ),
            link=dict(
                source=[node_dict[s] for s in sources],
                target=[node_dict[t] for t in targets],
                value=values
            )
        )])
        
        fig.update_layout(title="Reply Relationships Between Agents (Sankey)", height=500)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No reply relationship data available")


def display_agent_profiles(agents):
    """显示Agent画像"""
    st.header("👥 Agent Profiles")
    
    # 创建选项卡，优先使用配置中的英文名
    name_map = st.session_state.get('name_map', {})
    agent_names = [name_map.get(a['agent_id'], a['name']) for a in agents]
    selected_agent_name = st.selectbox("Select an agent to view details", agent_names)

    # 找到选中的Agent对象
    selected_agent = None
    for a in agents:
        display = name_map.get(a['agent_id'], a['name'])
        if display == selected_agent_name:
            selected_agent = a
            break
    if selected_agent is None:
        selected_agent = agents[0]
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Basic Info")
        st.write(f"**Role:** {selected_agent['role']}")
        st.write(f"**Background:** {selected_agent['background']}")
    
    with col2:
        st.subheader("Attributes")
        st.write(f"**Stance:** {selected_agent['stance']}")
        st.write(f"**Personality:** {selected_agent['personality']}")
        st.write(f"**Style:** {selected_agent['style']}")


def export_data():
    """数据导出功能"""
    st.header("💾 Data Export")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Export Conversation (TXT)"):
            if os.path.exists("conversation_transcript.txt"):
                with open("conversation_transcript.txt", 'r', encoding='utf-8') as f:
                    st.download_button(
                        label="Download TXT",
                        data=f.read(),
                        file_name="conversation_transcript.txt",
                        mime="text/plain"
                    )
            else:
                st.warning("Conversation transcript file not found")
    
    with col2:
        if st.button("Export Data (JSON)"):
            if os.path.exists("conversation_data.json"):
                with open("conversation_data.json", 'r', encoding='utf-8') as f:
                    st.download_button(
                        label="Download JSON",
                        data=f.read(),
                        file_name="conversation_data.json",
                        mime="application/json"
                    )
            else:
                st.warning("Data file not found")


def main():
    """主函数"""
    display_header()

    # Load data
    data = load_conversation_data()

    if data is None:
        st.error("conversation_data.json not found")
        st.info("Please run the simulation to generate conversation data first")
        st.info("Tip: the page can be left open to monitor live progress once simulation runs")
        return

    # store in session state
    st.session_state.data = data
    # load name map (prefer English display names)
    st.session_state.name_map = load_agent_name_map()
    
    messages = data['messages']
    agents = data['agents']
    
    # display overview and sections
    display_overview(data)
    
    st.markdown("---")
    
    # 创建标签页
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💬 Conversation", "📊 Statistics", "😊 Sentiment", "🔗 Interaction Network", "👥 Agent Profiles"
    ])
    
    with tab1:
        num_messages = st.slider("Number of recent messages to display", 5, 50, 10)
        display_recent_messages(messages, num_messages)
    
    with tab2:
        plot_message_distribution(messages, agents)
        st.markdown("---")
        plot_timeline(messages)
    
    with tab3:
        analyze_sentiment(messages)
    
    with tab4:
        plot_interaction_network(messages, agents)
    
    with tab5:
        display_agent_profiles(agents)
    
    st.markdown("---")
    export_data()
    
    # Auto-refresh settings
    st.sidebar.header("⚙️ Settings")

    # Refresh interval selection
    refresh_interval = st.sidebar.selectbox(
        "Auto-refresh interval",
        ["Off", "2s", "5s", "10s"],
        index=1  # default 5s
    )

    auto_refresh = refresh_interval != "Off"

    if auto_refresh:
        interval_map = {"2s": 2, "5s": 5, "10s": 10}
        interval = interval_map[refresh_interval]
        st.sidebar.info(f"⏱️ Auto-refresh every {interval} seconds")
        import time
        time.sleep(interval)
        st.rerun()
    
    # 显示最后更新时间
    try:
        # try to get file modification time
        import os
        file_time = os.path.getmtime("conversation_data.json")
        file_datetime = datetime.fromtimestamp(file_time)
        st.sidebar.info(f"📅 Data last updated: {file_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    except:
        st.sidebar.info(f"📅 Page load time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 手动刷新按钮
    if st.sidebar.button("🔄 Refresh Now"):
        st.rerun()


if __name__ == "__main__":
    main()
