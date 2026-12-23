import json#mports JSON encoding/decoding support. Where: HTTP payload handling and result output. Why: converts Python dictionaries to JSON and parses API responses.
import os# imports operating-system utilities. Where: environment setup and script path resolution. Why: copies environment variables and locates app.py.
import socket# imports low-level networking support. Where: main(). Why: reserves an available local TCP port for the test server.
import statistics#imports statistical functions. Where: RAG test reporting. Why: calculates mean latency and prompt-token usage.
import subprocess#imports process management support. Where: main(). Why: starts and stops the Uvicorn server.
import sys#imports Python runtime details. Where: server startup. Why: runs Uvicorn with the current Python interpreter.
import tempfile# imports temporary-file and directory support. Where: main(). Why: isolates Chroma storage and server logs.
import time# imports sleep and timing support. Where: startup polling. Why: waits one second between server availability checks.
from urllib.error import HTTPError, URLError#imports HTTP/request error types. Where: request(). Why: handles API HTTP failures and connection errors.
from urllib.request import Request, urlopen# imports standard HTTP client functions. Where: request(). Why: sends HTTP requests without third-party dependencies.


def request(base: str, path: str, payload: dict | None = None) -> tuple[int, dict]:#defines a typed HTTP helper. Where: module level. Why: centralizes request creation and JSON response handling.
    data = json.dumps(payload).encode() if payload is not None else None#serializes an optional payload. Where: request(). Why: converts dictionaries to JSON bytes for POST requests and leaves GET requests without a body.
    req = Request(#begins construction of the HTTP request. Where: request(). Why: applies the URL, body, headers, and method together.
        base + path,#combines server address and route. Where: Request. Why: produces a complete endpoint URL.
        data=data,#attaches the JSON request body. Where: Request. Why: supplies POST payload data.
        headers={"content-type": "application/json"},#declares JSON content. Where: Request. Why: tells FastAPI how to interpret the body.
        method="POST" if data is not None else "GET",#chooses HTTP method automatically. Where: Request. Why: payload requests use POST; metadata or health checks use GET.
    )
    try:#begins HTTP exception handling.
        with urlopen(req, timeout=300) as response:#sends the request and opens its response. Where: request(). Why: waits up to 300 seconds and closes the connection automatically.
            return response.status, json.load(response)#returns status and parsed JSON. Where: successful requests. Why: gives the caller both HTTP status and response data.
    except HTTPError as error:#catches application-level HTTP errors. Where: request(). Why: FastAPI validation or endpoint failures can still return structured JSON.
        return error.code, json.loads(error.read())#returns HTTP status and error JSON. Where: error handling. Why: lets assertions verify statuses such as 422.


def require(condition: bool, message: str) -> None:#defines a smoke-test assertion helper. Where: module level. Why: converts failed expectations into clear runtime errors.
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    with tempfile.TemporaryDirectory(prefix="rag-smoke-") as chroma_path:
        env = os.environ.copy()
        env["CHROMA_PATH"] = chroma_path
        log = tempfile.TemporaryFile(mode="w+t")
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(600):
                if server.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(f"Uvicorn exited during startup:\n{log.read()[-4000:]}")
                try:
                    status, _ = request(base, "/openapi.json")
                    if status == 200:
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("API did not start within 10 minutes")

            documents = [
                "Canberra is the capital city of Australia.",
                "An adult octopus has three hearts.",
                "Pure water freezes at zero degrees Celsius at standard atmospheric pressure.",
            ]
            for text in documents:
                status, result = request(base, "/documents", {"text": text})
                require(status == 200 and result["chunks"] == 1, f"ingest failed: {result}")

            cases = [
                ("What is Australia's capital?", "canberra"),
                ("How many hearts does an octopus have?", "three hearts"),
                ("At what temperature does pure water freeze?", "zero degrees celsius"),
            ]
            for k in (1, 3):
                results = []
                for question, expected in cases:
                    status, result = request(base, "/ask", {"question": question, "k": k})
                    require(status == 200, f"RAG request failed: {result}")
                    hit = any(expected in source.lower() for source in result["sources"])
                    require(hit, f"expected source not retrieved for: {question}")
                    require(
                        result["metrics"]["prompt_tokens"] <= 2000,
                        "prompt exceeded the configured input-token budget",
                    )
                    require(
                        result["metrics"]["completion_tokens"]
                        <= int(env.get("MAX_OUTPUT_TOKENS", "96")),
                        "completion exceeded the configured output-token budget",
                    )
                    results.append(result["metrics"])
                print(json.dumps({
                    "k": k,
                    "source_hit_rate": 1.0,
                    "mean_latency_ms": round(statistics.mean(row["latency_ms"] for row in results), 2),
                    "mean_prompt_tokens": round(statistics.mean(row["prompt_tokens"] for row in results), 2),
                }))

            status, result = request(
                base, "/ask", {"question": "What is two plus two?", "mode": "direct"}
            )
            require(status == 200 and result["metrics"]["retrieved_chunks"] == 0, "direct mode failed")

            status, result = request(
                base, "/ask", {"question": "What is the chemical formula for ozone?"}
            )
            require(
                status == 200
                and result["metrics"]["retrieved_chunks"] == 0
                and result["answer"].startswith("I don't know"),
                "unrelated query was not rejected",
            )

            status, result = request(
                base, "/documents", {"text": "A sentence about chunking. " * 100}
            )
            require(status == 200 and result["chunks"] > 1, "long document was not chunked")
            status, _ = request(base, "/documents", {"text": "   "})
            require(status == 422, "blank document was not rejected")
            print("PASS: direct mode, irrelevant-query rejection, chunking, and blank-input validation")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            log.close()


if __name__ == "__main__":
    main()
