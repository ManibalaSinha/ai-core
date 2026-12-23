import os#What: imports OS utilities. Where: module startup. Why: reads environment variables such as model names and paths.
import time#What: imports timing functions. Where: /ask endpoint. Why: measures request latency.
from typing import Literal#What: imports a literal-type constraint. Where: Question.mode. Why: restricts mode to rag or direct.
from uuid import uuid4#imports UUID generation. Where: /documents. Why: gives each uploaded document a unique ID.

from fastapi import FastAPI, HTTPException#imports FastAPI application support and HTTP errors. Where: application and endpoints. Why: defines the API and returns validation errors.
from pydantic import BaseModel, Field#imports request-validation types. Where: Document and Question. Why: validates JSON fields, types, lengths, and ranges.
from langchain_chroma import Chroma# imports the Chroma vector database wrapper. Where: global db and endpoints. Why: stores and retrieves embedded document chunks.
from langchain_huggingface import HuggingFaceEmbeddings#imports embedding-model support. Where: db configuration. Why: converts text into numerical vectors for similarity search.
from langchain_text_splitters import RecursiveCharacterTextSplitter#imports a text-splitting utility. Where: global splitter. Why: divides documents into manageable retrieval chunks.
from transformers import AutoTokenizer, pipeline#imports Hugging Face tokenization and generation tools. Where: global model initialization. Why: prepares input text and generates answers.

app = FastAPI()#creates the FastAPI application. Where: module level. Why: registers and serves the API routes below.
model_name = os.getenv("HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")#selects the text-generation model. Where: module-level configuration. Why: uses HF_MODEL if supplied, otherwise Qwen 2.5 with 0.5 billion parameters.
max_input_tokens = 2000#sets the maximum prompt size. Where: module-level configuration. Why: prevents prompts from becoming too large for the model.
max_output_tokens = int(os.getenv("MAX_OUTPUT_TOKENS", "96"))#sets the maximum generated tokens. Where: /ask. Why: uses MAX_OUTPUT_TOKENS or defaults to 96.
max_l2_distance = float(os.getenv("MAX_L2_DISTANCE", "1.2"))#sets the retrieval-distance threshold. Where: /ask. Why: rejects document chunks that are too dissimilar, defaulting to 1.2.
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)#creates the document chunker. Where: /documents. Why: creates 1000-character chunks with 150 characters of overlap to preserve context.
db = Chroma(#starts construction of the vector database. Where: module startup. Why: initializes persistent document storage.
    collection_name="knowledge_local",#names the Chroma collection. Where: the db object. Why: separates this application's knowledge from other collections.
    persist_directory=os.getenv("CHROMA_PATH", "./chroma-data"),#elects the database directory. Where: db configuration. Why: preserves embeddings on disk using CHROMA_PATH or ./chroma-data.
    embedding_function=HuggingFaceEmbeddings(#configures embeddings for stored and searched text. Where: db. Why: both operations must use the same embedding model.
        model_name=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),#select the embedding model and configure it. Where: HuggingFaceEmbeddings. Why: use EMBEDDING_MODEL or the small MiniLM model; model_kwargs={"device": "cpu"} forces CPU execution.
        model_kwargs={"device": "cpu"},#model_kwargs={"device": "cpu"} forces CPU execution.
        encode_kwargs={"normalize_embeddings": True},#normalizes embedding vectors. Where: embedding generation. Why: normalized vectors make similarity comparisons more reliable.
    ),
)
tokenizer = AutoTokenizer.from_pretrained(model_name)#downloads or loads the model tokenizer. Where: module startup. Why: converts text to tokens and back into text consistently with the generation model.
generator = pipeline(#creates the text-generation pipeline. Where: module startup. Why: provides a reusable interface for generating answers.
    "text-generation",#specifies the pipeline task. Where: pipeline. Why: selects Hugging Face text-generation behavior.
    model=model_name,#assigns the same generation model. Where: pipeline. Why: ensures generated text matches the loaded tokenizer.
    tokenizer=tokenizer,#assigns the tokenizer. Where: pipeline. Why: handles prompt encoding and generated text decoding.
    device=-1,#uses CPU inference. Where: generation configuration. Why: -1 means the pipeline will not require a GPU.
)


class Document(BaseModel):
    text: str = Field(min_length=1)#defines the document upload JSON schema. Where: /documents. Why: requires a non-empty string named text.


class Question(BaseModel):#class defines the question request schema. Where: /ask. Why: validates all request fields before endpoint logic runs.
    question: str = Field(min_length=1, max_length=4096)#requires a non-empty question up to 4096 characters. Where: request validation. Why: prevents blank or excessively large questions.
    k: int = Field(default=1, ge=1, le=10)#defines how many chunks to retrieve. Where: request validation. Why: defaults to one chunk and allows at most ten.
    mode: Literal["rag", "direct"] = "rag"#selects retrieval mode. Where: request validation. Why: defaults to RAG and prevents unsupported values.

@app.post("/documents")#registers a POST route. Where: FastAPI application. Why: accepts document text for indexing.
def add_document(document: Document):#defines the route handler. Where: /documents. Why: receives a validated Document object.
    text = document.text.strip()#removes leading and trailing whitespace. Where: document handler. Why: avoids storing empty-looking or padded text.
    if not text:#checks whether whitespace removal left no content. Where: document handler. Why: rejects text that Pydantic considered valid only because it contained whitespace.
        raise HTTPException(status_code=422, detail="Document text cannot be blank")#raises an HTTP 422 validation error. Where: /documents. Why: tells the caller that document text is blank.
    chunks = splitter.split_text(text)#divides the document into overlapping chunks. Where: document handler. Why: creates smaller pieces suitable for embedding and retrieval.
    document_id = uuid4().hex#generates a unique document identifier. Where: document handler. Why: lets the API distinguish this upload and group its chunks.
    ids = db.add_texts(#stores chunk text and embeddings. Where: Chroma db. Why: makes chunks searchable through similarity search.
        chunks,#supplies the text chunks. Where: db.add_texts. Why: these become the indexed documents.
        metadatas=[#creates metadata for each chunk. Where: db.add_texts. Why: records the shared document ID and chunk position; range(len(chunks)) assigns indexes from zero.
            {"document_id": document_id, "chunk_index": index}
            for index in range(len(chunks))
        ],
    )
    return {"id": document_id, "chunks": len(ids)}#returns upload status. Where: /documents response. Why: exposes the document ID and number of stored chunks.


@app.post("/ask")#registers the question POST route. Where: FastAPI application. Why: provides RAG and direct-answer behavior.
def ask(request: Question):#defines the question handler. Where: /ask. Why: receives validated question, retrieval count, and mode.
    started = time.perf_counter()#records a high-resolution start time. Where: request handler. Why: enables an accurate latency measurement.
    raw_question = request.question.strip()#removes surrounding whitespace. Where: question handler. Why: cleans the question before tokenization and retrieval.
    if not raw_question:# checks for whitespace-only questions. Where: question handler. Why: provides a clear 422 error for an effectively empty input.
        raise HTTPException(status_code=422, detail="Question cannot be blank")#rejects a blank question. Where: /ask. Why: prevents an empty prompt from reaching retrieval or generation.
    question_tokens = tokenizer.encode(raw_question, add_special_tokens=False)[:512]#encodes and truncates the question to 512 tokens. Where: question preparation. Why: add_special_tokens=False omits chat tokens; limiting length keeps retrieval input predictable.
    question = tokenizer.decode(question_tokens, skip_special_tokens=True)#converts truncated tokens back to text. Where: question preparation. Why: produces normalized text for retrieval and prompting.
    scored_docs = (#searches Chroma or skips retrieval. Where: /ask. Why: RAG mode retrieves k similar chunks; direct mode leaves the source list empty.
        db.similarity_search_with_score(question, k=request.k)
        if request.mode == "rag"
        else []
    )
    docs = [doc for doc, distance in scored_docs if distance <= max_l2_distance]#filters retrieved chunks by distance. Where: retrieval pipeline. Why: keeps only sufficiently relevant chunks, based on the configured L2 threshold.
    sources = [doc.page_content for doc in docs]#extracts readable text from accepted chunks. Where: retrieved documents. Why: supplies context to the prompt and response metadata.
    system = (#creates the system instruction. Where: prompt construction. Why: RAG mode says to answer only from context and admit uncertainty; direct mode requests one concise sentence.
        "Answer using only the provided context. If it doesn't contain the answer, "
        "say you don't know. Keep the answer concise."
        if request.mode == "rag"
        else "Answer the question in one concise sentence."
    )

    def make_prompt() -> str:#defines a prompt builder. Where: /ask closure. Why: allows rebuilding the prompt after removing oversized sources.
        return tokenizer.apply_chat_template(#applies the model's chat template. Where: make_prompt. Why: produces the expected system/user message format while disabling automatic tokenization.
            [
                {"role": "system", "content": system},#adds the instruction message. Where: chat template. Why: controls answer behavior.
                {
                    "role": "user",#builds the user message. Where: chat template. Why: includes retrieved context plus question in RAG mode, or only the question in direct mode.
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

    prompt = make_prompt()#creates the initial prompt. Where: question handler. Why: prepares the first generation attempt.
    while sources and len(tokenizer.encode(prompt, add_special_tokens=False)) > max_input_tokens:#starts prompt-size enforcement. Where: /ask. Why: continues removing chunks until the prompt fits or no sources remain.
        sources.pop()#removes the lowest-priority remaining chunk. Where: prompt-size loop. Why: chunks are assumed to remain in retrieval relevance order.
        prompt = make_prompt()#rebuilds the prompt after removal. Where: prompt-size loop. Why: recalculates its token count with the updated context.
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)#encodes the final prompt. Where: metrics. Why: calculates the actual prompt token count.
    if request.mode == "rag" and not sources:#detects RAG retrieval with no usable context. Where: answer generation. Why: avoids generating an unsupported answer.
        answer = "I don't know based on the available documents."#returns a fallback answer. Where: RAG response. Why: honestly communicates that no accepted document context exists.
    else:
        answer = generator(#runs text generation. Where: direct mode or RAG with context. Why: generates the answer from the final prompt using deterministic decoding.
            prompt,#upplies the chat-formatted prompt. Where: generator. Why: is the model's complete input.
            max_new_tokens=max_output_tokens,#limits generated length. Where: generator. Why: prevents responses exceeding the configured token budget.
            do_sample=False,#disables random sampling. Where: generator. Why: makes repeated runs deterministic.
            return_full_text=False,#hides the original prompt. Where: generator. Why: returns only generated answer text.
        )[0]["generated_text"]
    return {#returns the API result. Where: /ask response. Why: reports the answer, used sources, and operational metrics.
        "answer": answer,
        "sources": sources,
        "metrics": {
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),#measures total request time. Where: metrics. Why: rounds elapsed seconds to milliseconds for observability.
            "prompt_tokens": len(prompt_tokens),#reports final prompt size. Where: metrics. Why: helps detect context-window pressure.
            "completion_tokens": len(tokenizer.encode(answer, add_special_tokens=False)),#counts answer tokens. Where: metrics. Why: reports the size of generated output.
            "retrieved_chunks": len(sources),#reports remaining source count. Where: metrics. Why: indicates how much retrieved context reached the prompt.
        },
    }
