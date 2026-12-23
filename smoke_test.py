import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(base: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        base + path,
        data=data,
        headers={"content-type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    try:
        with urlopen(req, timeout=300) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.loads(error.read())


def require(condition: bool, message: str) -> None:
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
