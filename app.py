import streamlit as st
import pandas as pd
import json

# Импортируем логику из нашего main.py
from main import AdSimulator, get_llm, OptimizeAdsTool, build_graph

st.set_page_config(page_title="AI Media Buyer MVP", page_icon="📈", layout="wide")

st.title("🤖 AI Media Buyer Agent Dashboard")
st.markdown("Этот дашборд визуализирует работу циклического агента на базе **LangGraph**, который автоматически управляет рекламными бюджетами.")

# --- Панель управления (Sidebar) ---
with st.sidebar:
    st.header("Настройки симуляции")
    api_key_primary = st.text_input("OpenAI API Key (Primary)", type="password", help="Используется в первую очередь. Если не указан, берется из переменных среды.")
    api_key_fallback = st.text_input("OpenAI API Key (Fallback)", type="password", help="Используется, если Primary не работает.")
    
    days_to_simulate = st.slider("Сколько дней симулировать?", min_value=1, max_value=5, value=3)
    
    st.markdown("---")
    st.markdown("**Правила агента:**\n- 🎯 Target CPA: $15\n- 💸 Бюджет: $150/день\n- ⛔ Слив: spend>$20 & leads=0\n- ⬇️ Дорого: CPA > $19.50\n- ⬆️ Масштаб: CPA < $15.00")
    
    start_btn = st.button("▶ Запустить симуляцию", type="primary", use_container_width=True)

# --- Вспомогательные функции ---
def run_simulation(llm_client, days):
    # Инициализация симулятора и графа
    simulator = AdSimulator()
    llm_with_tools = llm_client.bind_tools([OptimizeAdsTool])
    app = build_graph(llm_with_tools, simulator)
    
    # 2 дня периода обучения
    simulator.step([])
    simulator.step([])
    
    current_state = {
        "messages": [],
        "metrics": simulator.get_metrics(),
    }
    
    history = []
    
    progress_bar = st.progress(0)
    
    for day in range(1, days + 1):
        # Выполняем шаг графа
        result = app.invoke(current_state)
        
        # Обновляем состояние
        current_state["messages"] = list(result["messages"])
        current_state["metrics"] = simulator.get_metrics()
        
        # Извлекаем мысли и действия
        ai_msgs = [m for m in result["messages"] if m.type == "ai"]
        thoughts = ai_msgs[-1].content.strip() if ai_msgs and ai_msgs[-1].content else "Принято решение, вызван инструмент."
        
        actions = []
        if ai_msgs and ai_msgs[-1].tool_calls:
            for tc in ai_msgs[-1].tool_calls:
                actions.extend(tc["args"].get("actions", []))
                
        # Сохраняем в историю
        history.append({
            "day": day,
            "thoughts": thoughts,
            "actions": actions,
            "metrics": simulator.get_metrics()
        })
        
        progress_bar.progress(day / days)
        
    return history, current_state["metrics"]

def dict_to_df(metrics_dict):
    df = pd.DataFrame.from_dict(metrics_dict, orient='index')
    # Форматируем столбцы
    if not df.empty:
        df['cpa_usd'] = df['cpa_usd'].apply(lambda x: f"${x:.2f}" if pd.notnull(x) else "—")
        df['daily_budget_usd'] = df['daily_budget_usd'].apply(lambda x: f"${x:.0f}")
        df['total_spend_usd'] = df['total_spend_usd'].apply(lambda x: f"${x:.2f}")
    return df

# --- Основная логика UI ---
if start_btn:
    st.session_state['simulation_run'] = True
    
    # Пытаемся получить LLM
    import os
    if api_key_primary: os.environ["OPENAI_API_KEY_PRIMARY"] = api_key_primary
    if api_key_fallback: os.environ["OPENAI_API_KEY_FALLBACK"] = api_key_fallback
    
    try:
        with st.spinner("Инициализация LLM..."):
            llm = get_llm(model="gpt-4o", temperature=0)
            
        with st.spinner("Идет симуляция... Пожалуйста, подождите (это займет пару минут)."):
            history, final_metrics = run_simulation(llm, days_to_simulate)
            
            st.session_state['history'] = history
            st.session_state['final_metrics'] = final_metrics
            
    except Exception as e:
        st.error(f"Ошибка инициализации или симуляции: {e}")

if st.session_state.get('simulation_run') and 'history' in st.session_state:
    st.success(f"Симуляция успешно завершена ({days_to_simulate} дней)!")
    
    # --- Итоговые KPI ---
    st.header("📊 Итоговые показатели")
    final_metrics = st.session_state['final_metrics']
    
    col1, col2, col3 = st.columns(3)
    total_spend = sum(m['total_spend_usd'] for m in final_metrics.values())
    total_leads = sum(m['total_leads'] for m in final_metrics.values())
    avg_cpa = total_spend / total_leads if total_leads > 0 else 0
    
    col1.metric("Общий расход", f"${total_spend:.2f}")
    col2.metric("Всего лидов", total_leads)
    
    if avg_cpa > 0:
        delta_val = 15 - avg_cpa
        col3.metric("Средний CPA (Цель $15)", f"${avg_cpa:.2f}", delta=f"{delta_val:+.2f} от цели", delta_color="normal")
    else:
        col3.metric("Средний CPA", "N/A")
    
    st.markdown("### Итоговая таблица рекламного кабинета")
    df = dict_to_df(final_metrics)
    st.dataframe(df, use_container_width=True)
    
    # --- Хронология событий ---
    st.header("📖 Хронология работы агента")
    
    for item in st.session_state['history']:
        day = item['day']
        with st.expander(f"📅 День оптимизации {day}", expanded=True):
            col_thoughts, col_actions = st.columns([2, 1])
            
            with col_thoughts:
                st.markdown("**🧠 Мысли агента (Анализ данных):**")
                st.info(item['thoughts'])
                
            with col_actions:
                st.markdown("**🤖 Принятые действия:**")
                if not item['actions']:
                    st.write("Никаких действий.")
                for act in item['actions']:
                    if act['action'] == 'PAUSE':
                        st.error(f"⛔ PAUSE: `{act['ad_id']}`")
                    elif act['action'] == 'UPDATE_BUDGET':
                        st.success(f"💰 BUDGET: `{act['ad_id']}` ➔ ${act.get('new_budget', 0):.0f}")
                        
            st.markdown("**📊 Метрики после изменений:**")
            st.dataframe(dict_to_df(item['metrics']), use_container_width=True)
else:
    st.info("Настройте параметры в левой панели и нажмите **Запустить симуляцию**.")