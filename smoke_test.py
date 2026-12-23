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
    if not condition:#checks whether the expectation failed.
        raise RuntimeError(message)#raises an explicit test failure. Where: require(). Why: stops the smoke test with a useful diagnosis.


def main() -> None:#defines the test entry point. Where: module level. Why: starts and coordinates the complete smoke test.
    with socket.socket() as listener:#creates a temporary socket and closes it afterward.
        listener.bind(("127.0.0.1", 0))#requests an automatically selected loopback port. Where: test setup. Why: avoids a fixed, potentially occupied port.
        port = listener.getsockname()[1]#retrieves the selected port number. Where: test setup. Why: supplies the port to Uvicorn.

    with tempfile.TemporaryDirectory(prefix="rag-smoke-") as chroma_path:#creates isolated temporary storage. Where: test setup. Why: prevents smoke-test documents from modifying real Chroma data.
        env = os.environ.copy()#copies the current environment. Where: test setup. Why: preserves existing configuration while adding test overrides.
        env["CHROMA_PATH"] = chroma_path#points the app at temporary storage. Where: server environment. Why: keeps document and embedding data isolated to this test run.
        log = tempfile.TemporaryFile(mode="w+t")#creates a temporary readable/writable log file. Where: server setup. Why: captures startup and runtime output.
        server = subprocess.Popen(#starts Uvicorn as a child process. Where: test setup. Why: runs the real FastAPI app for end-to-end testing.
            [
                sys.executable,#defines the server command. Where: Popen. Why: launches app:app on the selected loopback port using the active Python interpreter.
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=os.path.dirname(os.path.abspath(__file__)),#sets the child process working directory. Where: server startup. Why: ensures app.py is found relative to smoke_test.py.
            env=env,#passes the prepared environment to Uvicorn.


            stdout=log,#redirects server standard output to the log file.
            stderr=subprocess.STDOUT,#combines stderr with stdout.
            text=True,#configures text-mode process streams.
        )
        base = f"http://127.0.0.1:{port}"#builds the API base URL. Where: test setup. Why: supplies a single address for subsequent requests.
        try:#begins cleanup-safe test operations.
            for _ in range(600):#allows up to 600 startup checks.
                if server.poll() is not None:#checks whether Uvicorn exited early.
                    log.seek(0)#moves to the beginning of the captured log.
                    raise RuntimeError(f"Uvicorn exited during startup:\n{log.read()[-4000:]}")#reports startup failure with the final 4000 log characters.
                try:# starts a startup-request exception block.
                    status, _ = request(base, "/openapi.json")#requests the API schema. Where: startup polling. Why: a 200 response confirms the server is ready.
                    if status == 200:#checks successful startup.
                        break#exits the startup polling loop.
                except (URLError, TimeoutError):#catches connection refusal and timeout conditions.
                    pass
                time.sleep(1)#waits one second before retrying.
            else:
                raise TimeoutError("API did not start within 10 minutes")
#Document ingestion tests
            documents = [#declares three known-fact documents.
                "Canberra is the capital city of Australia.",#stores a capital, octopus anatomy fact, and freezing-point fact. Where: test data. Why: creates distinct source documents for deterministic retrieval assertions.
                "An adult octopus has three hearts.",
                "Pure water freezes at zero degrees Celsius at standard atmospheric pressure.",
            ]
            for text in documents:#iterates over each document.
                status, result = request(base, "/documents", {"text": text})#uploads a document through the API.
                require(status == 200 and result["chunks"] == 1, f"ingest failed: {result}")#verifies successful ingestion. Where: /documents assertion. Why: each short document should produce exactly one chunk.
#RAG retrieval tests
            cases = [#declares question/expected-answer pairs.
                ("What is Australia's capital?", "canberra"),#supplies one fact query and expected text for each source.
                ("How many hearts does an octopus have?", "three hearts"),
                ("At what temperature does pure water freeze?", "zero degrees celsius"),
            ]
            for k in (1, 3):#supplies one fact query and expected text for each source.
                results = []# initializes metrics collection.
                for question, expected in cases:#iterates over the fact questions.
                    status, result = request(base, "/ask", {"question": question, "k": k})#sends a RAG request with the current retrieval count
                    require(status == 200, f"RAG request failed: {result}")#verifies successful API processing.

                    hit = any(expected in source.lower() for source in result["sources"])#checks retrieved source text for the expected fact. Where: RAG result validation. Why: confirms the correct document was retrieved rather than only checking that the request succeeded.

                    require(hit, f"expected source not retrieved for: {question}")#fails when the expected source is absent.
                    require(
                        result["metrics"]["prompt_tokens"] <= 2000,#verifies prompt token usage.
                        "prompt exceeded the configured input-token budget",
                    )
                    require(
                        result["metrics"]["completion_tokens"]
                        <= int(env.get("MAX_OUTPUT_TOKENS", "96")),#verifies generated completion length. Where: metrics assertion. Why: uses `MAX_OUTPUT_TOKENS` or the same default of 96.
                        "completion exceeded the configured output-token budget",
                    )
                    results.append(result["metrics"])#stores metrics for aggregate reporting.
                print(json.dumps({#begins JSON-formatted summary output.
                    "k": k,#reports the current retrieval count.
                    "source_hit_rate": 1.0,#reports a perfect retrieval hit rate.
                    "mean_latency_ms": round(statistics.mean(row["latency_ms"] for row in results), 2),#calculates average latency across the three questions.
                    "mean_prompt_tokens": round(statistics.mean(row["prompt_tokens"] for row in results), 2),#calculates average prompt size.
                }))
## Additional mode and validation tests
            status, result = request(
                base, "/ask", {"question": "What is two plus two?", "mode": "direct"}
            )#sends a direct-mode request. Where: `/ask` test. Why: verifies direct answering works without retrieval.
            require(status == 200 and result["metrics"]["retrieved_chunks"] == 0, "direct mode failed")#validates direct mode and confirms zero retrieved chunks.
            status, result = request(
                base, "/ask", {"question": "What is the chemical formula for ozone?"}
            )#sends an unrelated question in default RAG mode.
            require(#verifies irrelevant-query rejection. Where: result assertion. Why: requires HTTP success, zero retrieved chunks, and an answer beginning with “I don't know”.
                status == 200
                and result["metrics"]["retrieved_chunks"] == 0
                and result["answer"].startswith("I don't know"),
                "unrelated query was not rejected",
            )

            status, result = request(
                base, "/documents", {"text": "A sentence about chunking. " * 100}
            )#uploads a document whose text repeats 100 times.
            require(status == 200 and result["chunks"] > 1, "long document was not chunked")#confirms the repeated text exceeds one chunk.
            status, _ = request(base, "/documents", {"text": "   "})#uploads whitespace-only text.
            require(status == 422, "blank document was not rejected")#verifies blank-input validation.
            print("PASS: direct mode, irrelevant-query rejection, chunking, and blank-input validation")#prints success after every remaining smoke test passes.
        finally:#begins unconditional cleanup.
            if server.poll() is None:#checks whether Uvicorn is still running.
                server.terminate()#sends a graceful termination request.
                try:#begins bounded shutdown waiting.
                    server.wait(timeout=10)#waits up to ten seconds for process exit.
                except subprocess.TimeoutExpired:#catches timeout after graceful termination.
                    server.kill()#force-kills Uvicorn.
                    server.wait()#blocks until the child process exits and reaps it from the operating system's process table.
            log.close()#closes the temporary server log file.


if __name__ == "__main__":#checks whether this file was run directly.
    main()#invokes the smoke test when executed with `python smoke_test.py`.
