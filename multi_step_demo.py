import io
import math
import re
from typing import TypedDict
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()
client = genai.Client()

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"

app = FastAPI(title="RAG + Tool Calling + Multi-Step Agent API")

# مخزن مؤقت في الذاكرة لتخزين أجزاء الملف ومتجهاتها
vector_store: list[dict] = []


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


class MultiStepState(TypedDict):
    question: str
    top_k: int
    route: str
    fallback_used: bool
    signal_power: float | None
    noise_power: float | None
    step_output: str
    final_answer: str


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def get_embedding(text: str) -> list[float]:
    res = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
    return res.embeddings[0].values


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def retrieve_context(query: str, top_k: int = 3) -> str:
    if not vector_store:
        return "No PDF document has been uploaded yet."
    q_emb = get_embedding(query)
    scored = [
        (cosine_similarity(q_emb, item["embedding"]), item)
        for item in vector_store
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    top_results = scored[:top_k]
    return "\n\n---\n\n".join(item["text"] for _, item in top_results)


# --- الأدوات المتاحة للنموذج في مسار /agent-ask ---
def search_uploaded_pdf(query: str) -> dict:
    """Search the uploaded PDF document for information relevant to the user's query."""
    context = retrieve_context(query=query, top_k=3)
    return {"query": query, "retrieved_context": context}


def calculate_snr_db(signal_power: float, noise_power: float) -> dict:
    """Calculate Signal-to-Noise Ratio (SNR) in decibels (dB) from signal power and noise power."""
    if signal_power <= 0 or noise_power <= 0:
        return {"error": "Signal power and noise power must be positive numbers."}
    snr_db = 10 * math.log10(signal_power / noise_power)
    return {
        "signal_power": signal_power,
        "noise_power": noise_power,
        "snr_db": round(snr_db, 2),
    }


# --- خطوات الوكيل متعدد الخطوات (Multi-Step Agent) ---
def step_classify_and_extract(state: MultiStepState) -> dict:
    """الخطوة 1: تحديد المسار (snr / rag / general) واستخراج أرقام القدرة إن وُجدت."""
    q = state["question"]
    q_lower = q.lower()

    if any(k in q_lower for k in ["snr", "signal", "noise", "إشارة", "ضوضاء"]):
        numbers = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", q)]
        sig = numbers[0] if len(numbers) >= 1 else None
        noi = numbers[1] if len(numbers) >= 2 else None
        return {
            "route": "snr",
            "signal_power": sig,
            "noise_power": noi,
        }

    if any(k in q_lower for k in ["pdf", "document", "file", "ملف", "الكتاب", "الوثيقة", "المستند"]):
        return {"route": "rag"}

    return {"route": "general"}


def step_snr(state: MultiStepState) -> dict:
    """الخطوة 2أ: حساب SNR بالديسيبل عند توفر قيمتين موجبتين."""
    sig = state.get("signal_power")
    noi = state.get("noise_power")

    if sig is None or noi is None or sig <= 0 or noi <= 0:
        return {
            "step_output": (
                "يرجى تحديد قيمتين موجبتين لقدرة الإشارة (Signal Power) وقدرة الضوضاء (Noise Power) لحساب SNR."
            )
        }

    snr_db = 10 * math.log10(sig / noi)
    return {
        "step_output": (
            f"Signal Power = {sig}, Noise Power = {noi} -> SNR = {snr_db:.2f} dB"
        )
    }


def step_rag(state: MultiStepState) -> dict:
    """الخطوة 2ب: استرجاع السياق من PDF والإجابة بناءً عليه."""
    if not vector_store:
        return {"step_output": "NO_PDF_UPLOADED"}

    context = retrieve_context(query=state["question"], top_k=state["top_k"])
    prompt = f"""Answer ONLY using the context below.
If the answer is not clearly in the context, reply: "This information is not available in the document."

Context:
{context}

Question:
{state["question"]}
"""
    res = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return {"step_output": res.text.strip()}


def needs_rag_fallback(state: MultiStepState) -> bool:
    """التحقق: هل نحتاج إلى تراجع تلقائي للمسار العام بعد محاولة RAG؟"""
    out = state.get("step_output", "")
    return (
        out == "NO_PDF_UPLOADED"
        or "This information is not available in the document." in out
    )


def step_general(state: MultiStepState) -> dict:
    """الخطوة 2ج: الإجابة عن سؤال عام عبر النموذج."""
    res = client.models.generate_content(
        model=CHAT_MODEL,
        contents=f"أجب بدقة ووضوح باللغة العربية:\n{state['question']}",
    )
    return {"step_output": res.text.strip()}


def step_finalize(state: MultiStepState) -> dict:
    """الخطوة 3: صياغة الإجابة النهائية وتوضيح المسار أو التراجع إن حدث."""
    fallback_note = " (مع تراجع تلقائي إلى المسار العام)" if state.get("fallback_used") else ""
    return {
        "final_answer": f"[المسار: {state['route']}{fallback_note}]\n{state['step_output']}"
    }


def run_multi_step_pipeline(question: str, top_k: int = 3) -> MultiStepState:
    state: MultiStepState = {
        "question": question,
        "top_k": top_k,
        "route": "",
        "fallback_used": False,
        "signal_power": None,
        "noise_power": None,
        "step_output": "",
        "final_answer": "",
    }

    state.update(step_classify_and_extract(state))

    if state["route"] == "snr":
        state.update(step_snr(state))
    elif state["route"] == "rag":
        state.update(step_rag(state))
        if needs_rag_fallback(state):
            state["fallback_used"] = True
            state.update(step_general(state))
    else:
        state.update(step_general(state))

    state.update(step_finalize(state))
    return state


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid PDF file.")

    content = await file.read()
    reader = PdfReader(io.BytesIO(content))
    pages_text = [
        f"--- Page {i + 1} ---\n{page.extract_text() or ''}"
        for i, page in enumerate(reader.pages)
        if (page.extract_text() or "").strip()
    ]
    full_text = "\n\n".join(pages_text)

    if not full_text.strip():
        raise HTTPException(status_code=400, detail="No readable text found in the PDF.")

    chunks = chunk_text(full_text)[:15]

    vector_store.clear()
    for idx, chunk in enumerate(chunks):
        emb = get_embedding(chunk)
        vector_store.append({"id": idx, "text": chunk, "embedding": emb})

    return {
        "message": "PDF processed and indexed successfully",
        "filename": file.filename,
        "indexed_chunks": len(vector_store),
    }


@app.post("/ask")
def ask_question(payload: QuestionRequest):
    if not vector_store:
        raise HTTPException(status_code=400, detail="Please upload a PDF first via /upload-pdf")

    context = retrieve_context(query=payload.question, top_k=payload.top_k)
    prompt = f"""Answer ONLY using the context below.
If the answer is not clearly in the context, reply: "This information is not available in the document."

Context:
{context}

Question:
{payload.question}
"""
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
    )

    return {
        "question": payload.question,
        "answer": response.text,
    }


@app.post("/agent-ask")
def agent_ask(payload: QuestionRequest):
    config = types.GenerateContentConfig(
        tools=[search_uploaded_pdf, calculate_snr_db],
        temperature=0.2,
    )
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=payload.question,
        config=config,
    )

    return {
        "question": payload.question,
        "answer": response.text,
    }


@app.post("/multi-step-ask")
def multi_step_ask(payload: QuestionRequest):
    result = run_multi_step_pipeline(question=payload.question, top_k=payload.top_k)
    return {
        "question": payload.question,
        "route": result["route"],
        "fallback_used": result["fallback_used"],
        "step_output": result["step_output"],
        "answer": result["final_answer"],
    }