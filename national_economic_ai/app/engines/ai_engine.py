"""
ai_engine.py - "Forecasting, analysis and policy generation" (the language part).

ask() = find relevant documents (rag.py) + economic numbers, then ask the LLM.
If no API key is set, it returns the retrieved text so the app still works.
"""
from app.config import DOCS_DIR, GROQ_API_KEY, LLM_MODEL
from app.engines.rag import DocumentIndex

_index = DocumentIndex(DOCS_DIR)


def ask(question: str, economic_summary: str = "") -> dict:
    sources = _index.search(question)
    context = "\n\n".join(f"[{s['source']}] {s['text']}" for s in sources)

    prompt = (
        "You are an economic policy assistant for a government.\n"
        "Use ONLY the documents and numbers below. If they are not enough, say so.\n\n"
        f"ECONOMIC NUMBERS:\n{economic_summary}\n\nDOCUMENTS:\n{context}\n\n"
        f"QUESTION: {question}"
    )

    if not GROQ_API_KEY:
        answer = ("(No LLM key set - showing retrieved documents.)\n" + context) if context \
            else "No relevant documents found, and no LLM key is configured."
    else:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        reply = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = reply.choices[0].message.content

    return {"answer": answer, "sources": [s["source"] for s in sources]}
