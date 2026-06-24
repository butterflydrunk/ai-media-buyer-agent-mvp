"""
AI Media Buyer Agent — MVP / Proof of Concept
==============================================
Архитектура : LangGraph (Stateful Agent Loop) + AdSimulator (Mock)
Запуск      : python main.py
Зависимости : pip install langchain-core langchain-openai langgraph pydantic
"""

import json
import os
import random
import copy
from typing import TypedDict, Annotated, Sequence
import operator

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field


# ==============================================================================
# BLOCK 0 — API KEY SETUP WITH FALLBACK
# ==============================================================================

def get_llm(model: str = "gpt-4o", temperature: float = 0) -> ChatOpenAI:
    """
    Возвращает инициализированный LLM-клиент.
    Приоритет: PRIMARY → FALLBACK (автоматическое переключение при ошибке).
    """
    primary_key = os.getenv("OPENAI_API_KEY_PRIMARY") or os.getenv("OPENAI_API_KEY")
    fallback_key = os.getenv("OPENAI_API_KEY_FALLBACK")
    keys = [(i + 1, k) for i, k in enumerate([primary_key, fallback_key]) if k]

    if not keys:
        raise EnvironmentError(
            "API-ключ не найден. Установите переменную окружения:\n"
            "  export OPENAI_API_KEY_PRIMARY='sk-...'\n"
            "  export OPENAI_API_KEY_FALLBACK='sk-...'  # опционально"
        )

    last_err = None
    for idx, key in keys:
        try:
            client = ChatOpenAI(model=model, temperature=temperature, api_key=key)
            # Быстрая ping-проверка ключа
            client.invoke([HumanMessage(content="ping")])
            print(f"[✅ AUTH] Активен ключ #{idx} ({key[:12]}...)")
            return client
        except Exception as exc:
            print(f"[⚠️  WARN] Ключ #{idx} недоступен: {exc}")
            last_err = exc

    raise RuntimeError(f"Все ключи недоступны. Последняя ошибка: {last_err}")


# ==============================================================================
# BLOCK 3 — AD SIMULATOR (MOCK ENVIRONMENT)
# ==============================================================================

class AdSimulator:
    """
    Изолированный Python Mock-симулятор рекламной площадки.
    Три объявления с разной «скрытой» эффективностью:
      ad_1_bleeder   — высокий расход, нулевые лиды
      ad_2_expensive — лиды есть, CPA выше цели
      ad_3_winner    — низкий CPA, высокий ROI
    """

    def __init__(self):
        self.day = 0
        self.ads = {
            "ad_1_bleeder": {
                "name": "Creativo #1 (Слив)",
                "status": "ACTIVE",
                "budget": 50.0,
                "spend": 0.0,
                "leads": 0,
                "_cpa_base": float("inf"),   # никогда не конвертит
            },
            "ad_2_expensive": {
                "name": "Creativo #2 (Дорогие лиды)",
                "status": "ACTIVE",
                "budget": 50.0,
                "spend": 0.0,
                "leads": 0,
                "_cpa_base": 25.0,           # CPA > Target ($15)
            },
            "ad_3_winner": {
                "name": "Creativo #3 (Победитель)",
                "status": "ACTIVE",
                "budget": 50.0,
                "spend": 0.0,
                "leads": 0,
                "_cpa_base": 8.0,            # CPA << Target
            },
        }

    # ------------------------------------------------------------------ #
    def get_state(self) -> dict:
        """Глубокая копия текущего состояния (включает служебные поля)."""
        return copy.deepcopy(self.ads)

    def get_metrics(self) -> dict:
        """Упрощённый словарь метрик — именно его видит LLM."""
        result = {}
        for ad_id, s in self.ads.items():
            cpa = round(s["spend"] / s["leads"], 2) if s["leads"] > 0 else None
            result[ad_id] = {
                "name":             s["name"],
                "status":           s["status"],
                "daily_budget_usd": s["budget"],
                "total_spend_usd":  round(s["spend"], 2),
                "total_leads":      s["leads"],
                "cpa_usd":          cpa,
            }
        return result

    # ------------------------------------------------------------------ #
    def step(self, actions: list) -> dict:
        """
        Принимает действия агента → применяет → симулирует 1 день открутки.

        actions: [
          {"ad_id": "ad_1_bleeder",  "action": "PAUSE"},
          {"ad_id": "ad_3_winner",   "action": "UPDATE_BUDGET", "new_budget": 80.0},
        ]
        """
        # 1. Применяем действия
        for act in actions:
            ad_id = act.get("ad_id", "")
            if ad_id not in self.ads:
                continue
            if act["action"] == "PAUSE":
                self.ads[ad_id]["status"] = "PAUSED"
                print(f"  [SIM] ⛔  {ad_id} → PAUSED")
            elif act["action"] == "UPDATE_BUDGET" and "new_budget" in act:
                old = self.ads[ad_id]["budget"]
                self.ads[ad_id]["budget"] = float(act["new_budget"])
                print(f"  [SIM] 💰  {ad_id}: ${old:.0f} → ${act['new_budget']:.0f}/день")

        # 2. Симулируем один день открутки (шум ±10/30%)
        self.day += 1
        for ad_id, s in self.ads.items():
            if s["status"] == "PAUSED":
                continue
            daily_spend = s["budget"] * random.uniform(0.9, 1.1)
            s["spend"] += daily_spend
            if s["_cpa_base"] != float("inf"):
                eff_cpa = s["_cpa_base"] * random.uniform(0.8, 1.3)
                s["leads"] += int(daily_spend / eff_cpa)

        return self.get_metrics()


# ==============================================================================
# BLOCK 4 — AGENT LOOP (LangGraph)
# ==============================================================================

# ── 4.1  State & Tool Schemas ─────────────────────────────────────────────── #

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    metrics:  dict   # то, что возвращает simulator.get_metrics()


class AdAction(BaseModel):
    ad_id:      str   = Field(description="ID объявления, напр. 'ad_1_bleeder'")
    action:     str   = Field(description="PAUSE или UPDATE_BUDGET")
    new_budget: float = Field(default=0.0, description="Новый бюджет (только для UPDATE_BUDGET)")


class OptimizeAdsTool(BaseModel):
    """Инструмент оптимизации рекламного кабинета. Применяет решения к объявлениям."""
    actions: list[AdAction] = Field(description="Список действий.")


# ── 4.2  System Prompt ────────────────────────────────────────────────────── #

SYSTEM_PROMPT = """Ты — Senior Performance Media Buyer. Цель: максимизировать ROI кампании.

## Параметры
- Target CPA: $15.00
- Общий дневной бюджет (все активные): не более $150

## Правила (строго соблюдать)
1. СТОП-КРАН:        total_spend > $20 И total_leads == 0  →  PAUSE
2. ДОРОГО:           cpa_usd > $19.50 (Target×1.3)         →  PAUSE или снизить бюджет на 30%
3. МАСШТАБИРОВАНИЕ:  cpa_usd < $15.00                       →  UPDATE_BUDGET (перераспределить бюджет остановленных)
4. ПЕРИОД ОБУЧЕНИЯ:  total_spend < $20                      →  не трогать

## Формат ответа
Краткое обоснование (2-3 предложения), затем вызов инструмента OptimizeAdsTool.
"""

# ── 4.3  Graph Nodes ──────────────────────────────────────────────────────── #

def agent_node(state: AgentState, llm_with_tools) -> dict:
    """LLM анализирует метрики и возвращает Tool Call с решениями."""
    metrics_json = json.dumps(state["metrics"], indent=2, ensure_ascii=False)
    prompt = f"Текущие накопленные метрики:\n{metrics_json}\n\nПрими решение и вызови инструмент."

    msgs = list(state.get("messages", []))
    if not msgs:
        msgs = [SystemMessage(content=SYSTEM_PROMPT)]
    msgs.append(HumanMessage(content=prompt))

    response = llm_with_tools.invoke(msgs)
    return {"messages": [response]}


def execute_tools_node(state: AgentState, simulator: AdSimulator) -> dict:
    """Парсит Tool Call → применяет действия к симулятору → возвращает новые метрики."""
    last_msg = state["messages"][-1]

    if not last_msg.tool_calls:
        # Агент решил не применять действий — просто прокручиваем день
        simulator.step([])
        return {"metrics": simulator.get_metrics()}

    all_actions = []
    tool_msgs = []

    for tc in last_msg.tool_calls:
        raw_actions = tc["args"].get("actions", [])
        print("\n[🤖 ДЕЙСТВИЯ АГЕНТА]")
        for act in raw_actions:
            arrow = "⛔ PAUSE" if act["action"] == "PAUSE" else f"💰 BUDGET → ${act.get('new_budget', 0):.0f}"
            print(f"  → {arrow} | {act['ad_id']}")
            all_actions.append(act)

        simulator.step(all_actions)
        tool_msgs.append(ToolMessage(
            content=f"✅ Применено {len(all_actions)} действий. Симулятор обновлён.",
            tool_call_id=tc["id"],
        ))

    return {"messages": tool_msgs, "metrics": simulator.get_metrics()}


def should_continue(state: AgentState) -> str:
    last_msg = state["messages"][-1]
    return "execute_tools" if last_msg.tool_calls else END


# ── 4.4  Build Graph ──────────────────────────────────────────────────────── #

def build_graph(llm_with_tools, simulator: AdSimulator):
    def _agent(s):   return agent_node(s, llm_with_tools)
    def _execute(s): return execute_tools_node(s, simulator)

    wf = StateGraph(AgentState)
    wf.add_node("agent",         _agent)
    wf.add_node("execute_tools", _execute)
    wf.set_entry_point("agent")
    wf.add_conditional_edges("agent", should_continue)
    wf.add_edge("execute_tools", END)
    return wf.compile()


# ── 4.5  Pretty Printer ───────────────────────────────────────────────────── #

def print_metrics(metrics: dict):
    W = 68
    print(f"\n{'─'*W}")
    print(f"{'📊  СТАТИСТИКА КАБИНЕТА':^{W}}")
    print(f"{'─'*W}")
    print(f"{'Объявление':<24} {'Стат':<7} {'Spend':>8} {'Leads':>6} {'CPA':>8} {'Budget':>8}")
    print(f"{'─'*W}")
    for v in metrics.values():
        icon  = "🟢" if v["status"] == "ACTIVE" else "🔴"
        cpa   = f"${v['cpa_usd']:.1f}" if v["cpa_usd"] else "—"
        print(
            f"{v['name']:<24} {icon}{v['status']:<6} "
            f"${v['total_spend_usd']:>7.1f} {v['total_leads']:>6} "
            f"{cpa:>8} ${v['daily_budget_usd']:>6.0f}"
        )
    print(f"{'─'*W}")


# ── 4.6  Entry Point ──────────────────────────────────────────────────────── #

def main():
    W = 68
    print("=" * W)
    print(f"{'🚀  AI MEDIA BUYER AGENT  —  MVP Simulation':^{W}}")
    print("=" * W)

    llm            = get_llm(model="gpt-4o", temperature=0)
    llm_with_tools = llm.bind_tools([OptimizeAdsTool])

    sim = AdSimulator()
    app = build_graph(llm_with_tools, sim)

    # 2 дня "периода обучения" — без действий агента
    print("\n[⏳ ПЕРИОД ОБУЧЕНИЯ] Симулируем 2 дня без вмешательства агента...")
    sim.step([])
    sim.step([])
    print_metrics(sim.get_metrics())

    state = {"messages": [], "metrics": sim.get_metrics()}

    # 3 дня оптимизации
    for day in range(1, 4):
        print(f"\n{'━'*W}")
        print(f"{'📅  ДЕНЬ ОПТИМИЗАЦИИ ' + str(day):^{W}}")
        print(f"{'━'*W}")

        result = app.invoke(state)

        # Мысли агента (текстовая часть до Tool Call)
        ai_msgs = [m for m in result["messages"] if m.type == "ai"]
        if ai_msgs and ai_msgs[-1].content:
            print(f"\n[🧠 МЫСЛИ АГЕНТА]:\n  {ai_msgs[-1].content.strip()}")

        state["messages"] = list(result["messages"])
        state["metrics"]  = sim.get_metrics()
        print_metrics(state["metrics"])

    print("\n" + "=" * W)
    print(f"{'✅  Симуляция завершена. 3 цикла оптимизации выполнено.':^{W}}")
    print("=" * W)


if __name__ == "__main__":
    main()
