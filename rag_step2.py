import math
from dotenv import load_dotenv
from google import genai
from rag_step1 import chunk_text, extract_text_from_pdf

load_dotenv()
client = genai.Client()

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"


def get_embedding(text: str) -> list[float]:
    res = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
    return res.embeddings[0].values


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


if __name__ == "__main__":
    full_text = extract_text_from_pdf("sample.pdf")
    chunks = chunk_text(full_text, 500, 100)[:5]
    print("Chunks count:", len(chunks))

    store = [{"text": c, "emb": get_embedding(c)} for c in chunks]
    q = "Who is the author mentioned in this document?"
    q_emb = get_embedding(q)
    best = sorted(store, key=lambda x: cosine_similarity(q_emb, x["emb"]), reverse=True)[:2]
    context = "\n---\n".join(x["text"] for x in best)

    ans = client.models.generate_content(
        model=CHAT_MODEL,
        contents=f"Answer ONLY from context:\n{context}\n\nQuestion: {q}"
    )
    print("Answer:\n", ans.text)