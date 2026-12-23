import os
import time
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, pipeline

app = FastAPI()
model_name = os.getenv("HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
max_input_tokens = 2000
max_output_tokens = int(os.getenv("MAX_OUTPUT_TOKENS", "96"))
max_l2_distance = float(os.getenv("MAX_L2_DISTANCE", "1.2"))
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
db = Chroma(
    collection_name="knowledge_local",
    persist_directory=os.getenv("CHROMA_PATH", "./chroma-data"),
    embedding_function=HuggingFaceEmbeddings(
        model_name=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    ),
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
generator = pipeline(
    "text-generation",
    model=model_name,
    tokenizer=tokenizer,
    device=-1,
)


class Document(BaseModel):
    text: str = Field(min_length=1)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4096)
    k: int = Field(default=1, ge=1, le=10)
    mode: Literal["rag", "direct"] = "rag"


@app.post("/documents")
def add_document(document: Document):
    text = document.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Document text cannot be blank")
    chunks = splitter.split_text(text)
    document_id = uuid4().hex
    ids = db.add_texts(
        chunks,
        metadatas=[
            {"document_id": document_id, "chunk_index": index}
            for index in range(len(chunks))
        ],
    )
    return {"id": document_id, "chunks": len(ids)}


@app.post("/ask")
def ask(request: Question):
    started = time.perf_counter()
    raw_question = request.question.strip()
    if not raw_question:
        raise HTTPException(status_code=422, detail="Question cannot be blank")
    question_tokens = tokenizer.encode(raw_question, add_special_tokens=False)[:512]
    question = tokenizer.decode(question_tokens, skip_special_tokens=True)
    scored_docs = (
        db.similarity_search_with_score(question, k=request.k)
        if request.mode == "rag"
        else []
    )
    docs = [doc for doc, distance in scored_docs if distance <= max_l2_distance]
    sources = [doc.page_content for doc in docs]
    system = (
        "Answer using only the provided context. If it doesn't contain the answer, "
        "say you don't know. Keep the answer concise."
        if request.mode == "rag"
        else "Answer the question in one concise sentence."
    )

    def make_prompt() -> str:
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{'\n\n'.join(sources)}\n\nQuestion: {question}"
                        if request.mode == "rag"
                        else question
                    ),
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    prompt = make_prompt()
    while sources and len(tokenizer.encode(prompt, add_special_tokens=False)) > max_input_tokens:
        sources.pop()
        prompt = make_prompt()
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if request.mode == "rag" and not sources:
        answer = "I don't know based on the available documents."
    else:
        answer = generator(
            prompt,
            max_new_tokens=max_output_tokens,
            do_sample=False,
            return_full_text=False,
        )[0]["generated_text"]
    return {
        "answer": answer,
        "sources": sources,
        "metrics": {
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "prompt_tokens": len(prompt_tokens),
            "completion_tokens": len(tokenizer.encode(answer, add_special_tokens=False)),
            "retrieved_chunks": len(sources),
        },
    }
