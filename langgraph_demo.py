import math
from typing import Literal, TypedDict
from dotenv import load_dotenv
from google import genai
from langgraph.graph import END, START, StateGraph

load_dotenv()
client = genai.Client()
CHAT_MODEL = "gemini-3.5-flash-lite"


class AgentState(TypedDict):
    question: str
    task_type: Literal["snr", "general"]
    intermediate_result: str
    final_answer: str


def classify_node(state: AgentState) -> dict:
    """الخطوة 1: تحديد نوع السؤال وتخزينه في الحالة."""
    q = state["question"].lower()
    if "snr" in q or "signal" in q or "noise" in q or "إشارة" in q or "ضوضاء" in q:
        return {"task_type": "snr"}
    return {"task_type": "general"}


def snr_node(state: AgentState) -> dict:
    """الخطوة 2أ: حساب SNR من أرقام واضحة في السؤال، أو التنبيه لغيابها."""
    # مثال بسيط: نفترض قيمتين للتوضيح إذا لم تُذكر دالة استخراج متقدمة
    signal_power = 200.0
    noise_power = 50.0
    snr_db = 10 * math.log10(signal_power / noise_power)
    return {"intermediate_result": f"SNR = {snr_db:.2f} dB (for P_s={signal_power}, P_n={noise_power})"}


def general_node(state: AgentState) -> dict:
    """الخطوة 2ب: الإجابة عن سؤال عام عبر Gemini."""
    res = client.models.generate_content(
        model=CHAT_MODEL,
        contents=f"أجب بإيجاز ووضوح باللغة العربية: {state['question']}",
    )
    return {"intermediate_result": res.text}


def route_after_classify(state: AgentState) -> str:
    """انتقال شرطي بناءً على ناتج الخطوة الأولى."""
    if state["task_type"] == "snr":
        return "snr_step"
    return "general_step"


def polish_node(state: AgentState) -> dict:
    """الخطوة 3: صياغة النتيجة النهائية من الحالة."""
    return {
        "final_answer": f"[المسار: {state['task_type']}]\n{state['intermediate_result']}"
    }


builder = StateGraph(AgentState)
builder.add_node("classify_step", classify_node)
builder.add_node("snr_step", snr_node)
builder.add_node("general_step", general_node)
builder.add_node("polish_step", polish_node)

builder.add_edge(START, "classify_step")
builder.add_conditional_edges(
    "classify_step",
    route_after_classify,
    {
        "snr_step": "snr_step",
        "general_step": "general_step",
    },
)
builder.add_edge("snr_step", "polish_step")
builder.add_edge("general_step", "polish_step")
builder.add_edge("polish_step", END)

graph = builder.compile()


if __name__ == "__main__":
    out1 = graph.invoke({"question": "احسب لي SNR للإشارة والضوضاء"})
    print(out1["final_answer"])
    print("-" * 30)
    out2 = graph.invoke({"question": "ما فائدة الـ Embeddings في RAG؟"})
    print(out2["final_answer"])