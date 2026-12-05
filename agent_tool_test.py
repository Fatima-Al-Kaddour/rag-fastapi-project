import math
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

CHAT_MODEL = "gemini-3.5-flash-lite"


def calculate_snr_db(signal_power: float, noise_power: float) -> dict:
    """Calculate Signal-to-Noise Ratio (SNR) in decibels (dB) given signal and noise power."""
    if signal_power <= 0 or noise_power <= 0:
        return {"error": "Signal power and noise power must be positive numbers."}
    snr_db = 10 * math.log10(signal_power / noise_power)
    return {
        "signal_power": signal_power,
        "noise_power": noise_power,
        "snr_db": round(snr_db, 2),
    }


def get_study_plan_tip(stage: str) -> dict:
    """Return practical advice for a specific stage in AI engineering (rag, tools, mcp)."""
    advice = {
        "rag": "ابدئي بتحسين جودة التقطيع والاسترجاع قبل تعديل الـ Prompt.",
        "tools": "اجعلي وصف كل أداة واضحاً ومحدداً حتى يختارها النموذج في الوقت الصحيح.",
        "mcp": "استخدمي MCP لتوحيد طريقة ربط الأدوات والبيانات بدلاً من كتابة لصق مخصص لكل تطبيق.",
    }
    key = stage.strip().lower()
    return {
        "stage": stage,
        "advice": advice.get(key, "اختبري كل أداة على سؤال مباشر وسؤال مضلل لتفهمي سلوك النموذج."),
    }


def run_agent(prompt: str) -> str:
    config = types.GenerateContentConfig(
        tools=[calculate_snr_db, get_study_plan_tip],
        temperature=0.2,
    )
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=config,
    )
    return response.text


if __name__ == "__main__":
    questions = [
        "إذا كانت قدرة الإشارة 200 وقدرة الضوضاء 50، كم قيمة SNR بالديسيبل؟",
        "أعطني نصيحة عملية لمرحلة tools في مساري.",
        "ما الفرق الأساسي بين Supervised و Unsupervised Learning؟",
    ]

    for idx, q in enumerate(questions, start=1):
        print(f"=== سؤال {idx}: {q} ===")
        print(run_agent(q))
        print()