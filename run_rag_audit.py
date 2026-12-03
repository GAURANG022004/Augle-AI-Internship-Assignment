
"""Run the two live Gemini audit scenarios on existing Colab results."""
import argparse
import json
import os
import re
from pathlib import Path

from llm_auditor import load_auditor


SCENARIOS = (
    ("find_small_boxes",
     "Call find_small_boxes with top_n=3 and use its result to report how many "
     "boxes were flagged, how many were checked, and the size criteria."),
    ("class_distribution",
     "Call class_distribution and use its result to report each class count "
     "and whether any classes are missing or underrepresented."),
)


def safe_error(error):
    # Use the provider's message rather than dumping request objects or headers.
    detail = str(getattr(error, "message", None) or str(error))
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        detail = detail.replace(key, "[REDACTED]")
    detail = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", detail)
    detail = re.sub(
        r"(?i)((?:api[_-]?key|x-goog-api-key|authorization|access_token)"
        r"[\"']?\s*[:=]\s*[\"']?(?:Bearer\s+)?)[^\s\"'&,}]+",
        r"\1[REDACTED]",
        detail,
    )
    return {
        "type": type(error).__name__,
        "http_status": getattr(error, "code", None) or getattr(error, "status_code", None),
        "message": detail,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit(annotations, metrics, out, model):
    out.mkdir(parents=True, exist_ok=True)
    evidence = {"provider": "gemini", "model": model, "scenarios": []}
    status = {"status": "failed", "provider": "gemini", "model": model, "scenarios_passed": 0}
    try:
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            status.update(status="not run", reason="GEMINI_API_KEY is missing or inaccessible.")
            print(status["reason"], flush=True)
            return
        print("Indexing existing annotations and metrics in ChromaDB.", flush=True)
        agent = load_auditor(annotations, metrics, out.parent / "vector_store",
                             "hash", "gemini", model, None)
        backend = agent.backend
        retrieve = agent.retrieve
        for name, prompt in SCENARIOS:
            print(f"{name}: retrieving evidence and requesting a native function call.", flush=True)
            backend.demo_tool = name
            backend.trace = {"requests": [], "native_calls": [], "tool_results": []}
            question = (
                prompt + " In the final answer, cite at least one exact retrieved chunk ID "
                f"in square brackets and explicitly name the {name} tool."
            )
            row = {"question": question, "expected_tool": name, "passed": False,
                   "retrieved_chunks": [], **backend.trace}
            evidence["scenarios"].append(row)

            def capture_retrieval(query):
                hits = list(retrieve(query))
                row["retrieved_chunks"].extend(
                    {"id": cid, "text": text, "distance": float(distance)}
                    for cid, text, distance in hits
                )
                return hits

            agent.retrieve = capture_retrieval
            try:
                result = agent.ask(question)
                row["answer"] = result.answer
                calls = [call for call in row["native_calls"] if call["name"] == name]
                successful_result = any(
                    tool["name"] == name
                    and any(tool["id"] == call["id"] for call in calls)
                    and isinstance(tool["response"].get("output"), dict)
                    and "error" not in tool["response"]["output"]
                    for tool in row["tool_results"]
                )
                returned = any(
                    request["phase"] == "return_tool_results" and request["response_received"]
                    for request in row["requests"]
                )
                answer = (result.answer or "").strip()
                checks = {
                    "retrieval": bool(row["retrieved_chunks"]),
                    "native_call": bool(calls),
                    "python_tool_result": successful_result,
                    "function_response_accepted": returned,
                    "final_answer": bool(answer and not answer.startswith("(tool-step limit")),
                    "cites_tool": name in answer.lower(),
                    "cites_retrieval": any(
                        f"[{chunk['id']}]" in answer for chunk in row["retrieved_chunks"]
                    ),
                }
                row["checks"] = checks
                row["passed"] = all(checks.values())
                print(f"{name}: {'passed' if row['passed'] else 'incomplete'}", flush=True)
                if not row["passed"]:
                    print("Missing checks:", [check for check, ok in checks.items() if not ok],
                          flush=True)
                if answer:
                    print(answer, flush=True)
            except Exception as error:
                row["error"] = safe_error(error)
                print(json.dumps(row["error"]), flush=True)
                if str(row["error"]["http_status"]) == "429":
                    status["reason"] = "Gemini quota still exhausted after bounded retries."
                    break
            finally:
                agent.retrieve = retrieve
    except Exception as error:
        status["error"] = safe_error(error)
        print(json.dumps(status["error"]), flush=True)
    finally:
        status["scenarios_passed"] = sum(row["passed"] for row in evidence["scenarios"])
        if status["scenarios_passed"] == 2:
            status["status"] = "passed"
        write_json(out / "audit_demo.json", evidence)
        write_json(out / "audit_status.json", status)
        print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    args = parser.parse_args()
    audit(args.ann, args.metrics, args.out, args.model)
