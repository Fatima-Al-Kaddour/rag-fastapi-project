from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages_text = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(f"--- صفحة {i + 1} ---\n{text}")

    return "\n\n".join(pages_text)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap يجب أن يكون أصغر من chunk_size")

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    pdf_file = "sample.pdf"
    full_text = extract_text_from_pdf(pdf_file)
    chunks = chunk_text(full_text, chunk_size=500, overlap=100)

    print(f"عدد الأحرف الكلي المستخرج: {len(full_text)}")
    print(f"عدد الأجزاء (Chunks): {len(chunks)}")
    if chunks:
        print("\n--- معاينة أول جزء ---")
        print(chunks[0][:300])