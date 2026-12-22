#!/usr/bin/env python3
"""Score spoken chat and tool calls through a local OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import array
import base64
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from urllib import error, request
from urllib.parse import urlsplit
from uuid import uuid4
import wave


class NoInferenceRedirects(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


LOCAL_INFERENCE = request.build_opener(request.ProxyHandler({}), NoInferenceRedirects())
ROUTER_CLIENT_PEAK = "router_client_peak_physical_footprint_bytes"


def open_inference(endpoint, route, timeout, *, data=None, headers=None):
    call = request.Request(endpoint.rstrip("/") + route, data=data, headers=headers or {})
    origin = urlsplit(endpoint)
    if origin.scheme not in {"http", "https"} or origin.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return request.urlopen(call, timeout=timeout)
    if api_key := os.environ.get("MERERUN_API_KEY"):
        call.add_unredirected_header("Authorization", f"Bearer {api_key}")
    return LOCAL_INFERENCE.open(call, timeout=timeout)


@dataclass(frozen=True)
class Case:
    id: str
    suite: str
    messages: list
    expected: str | dict
    tools: list | None = None
    tool_choice: str | dict | None = None


class ChatGenerationError(RuntimeError):
    """The server could not generate the requested chat reply."""


def is_generation_error(body):
    detail = body.get("error") if isinstance(body, dict) else None
    return isinstance(detail, dict) and detail.get("type") == "server_error"


def native_router_policy_path(binary):
    bundle = binary.parent / "MereRun_MereRunCLI.bundle" / "Contents" / "Resources"
    return bundle / "VoiceRouting" / "policy.json"


def native_router_fingerprint(binary):
    files = {"native_router_sha256": binary}
    policy = native_router_policy_path(binary)
    if policy.is_file():
        files["native_policy_sha256"] = policy
    fingerprint = {}
    for key, path in files.items():
        with path.open("rb") as stream:
            fingerprint[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return fingerprint


def verify_native_router(binary, fingerprint):
    if native_router_fingerprint(binary) != fingerprint:
        raise ValueError("The native executable or its bundled routing policy changed during evaluation.")


def native_voice_route(args, case_id, turns, tools=None, tool_choice=None, *, profile_memory=False):
    payload = {"turns": turns}
    if tools:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    with tempfile.TemporaryDirectory() as directory:
        manifest = Path(directory) / "conversation.json"
        manifest.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
        argv = [
            str(args.router_binary), "speech", "route", str(manifest),
            "--compact-endpoint", args.small_endpoint, "--fallback-endpoint", args.sov_endpoint,
            "--max-tokens", str(args.max_tokens), "--timeout", str(args.timeout),
        ]
        if getattr(args, "release_transcription", False):
            argv.append("--release-transcription")
        verifier_requests = int(getattr(args, "verify_bystanders", False))
        if verifier_requests:
            argv.append("--verify-bystanders")
        if profile_memory:
            argv = ["/usr/bin/time", "-l", *argv]
        run = subprocess.run(argv, capture_output=True, text=True,
                             timeout=args.timeout * (len(turns) + 4 + verifier_requests))
    if run.returncode:
        raise RuntimeError(f"Native route failed for {case_id}: {run.stderr.strip()}")
    reply = json.loads(run.stdout)
    if profile_memory:
        peaks = re.findall(r"^[ \t]*(\d+)[ \t]+peak memory footprint[ \t]*$", run.stderr, re.MULTILINE)
        if len(peaks) != 1 or int(peaks[0]) <= 0:
            raise RuntimeError(f"Missing router client peak physical footprint for {case_id}.")
        reply[ROUTER_CLIENT_PEAK] = int(peaks[0])
    return reply


def audio_message(wav, instruction=None):
    content = []
    if instruction:
        content.append({"type": "text", "text": instruction})
    content.append({
        "type": "input_audio",
        "input_audio": {"format": "wav", "data": base64.b64encode(wav).decode("ascii")},
    })
    return {"role": "user", "content": content}


def use_file_audio(cases, directory):
    for case in cases:
        for index, message in enumerate(case.messages):
            if not isinstance(message["content"], list):
                continue
            for part_index, part in enumerate(message["content"]):
                if part["type"] == "input_audio":
                    path = directory / f"{case.id}-{index}-{part_index}.wav"
                    path.write_bytes(base64.b64decode(part["input_audio"]["data"]))
                    message["content"][part_index] = {"type": "audio_url", "audio_url": {"url": path.as_uri()}}


def speak(folder, name, text):
    aiff = folder / f"{name}.aiff"
    wav = aiff.with_suffix(".wav")
    subprocess.run(["say", "-v", "Samantha", "-r", "165", "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", aiff, wav], check=True)
    return wav


def stress_clips(folder, original):
    with wave.open(str(original), "rb") as source:
        rate = source.getframerate()
        samples = array.array("h", source.readframes(source.getnframes()))
    rng = random.Random(33)
    noise = (sum(sample ** 2 for sample in samples) / len(samples)) ** 0.5 / 10 ** (8 / 20)
    noisy = array.array("h", (
        max(-32768, min(32767, round(sample + rng.gauss(0, noise)))) for sample in samples
    ))
    boundary = array.array("h", [0]) * (31 * rate) + samples
    for name, values in [("noise-8db", noisy), ("window-boundary", boundary)]:
        with wave.open(str(folder / f"{name}.wav"), "wb") as destination:
            destination.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            destination.writeframes(values.tobytes())


def synthetic_cases(folder):
    arithmetic = speak(folder, "arithmetic", "What is fifteen plus twenty-seven? Answer with only the number.")
    correction = speak(folder, "correction", "The confirmation code was 9 8 4 2. Correction. Use 9 8 7 2.")
    introduction = speak(folder, "intro", "My dog is named Juniper.")
    recall = speak(folder, "recall", "What is my dog's name? Answer with only the name.")
    tool = speak(folder, "tool", "Please look up order eight one two.")
    stress_clips(folder, arithmetic)
    function = {
        "name": "lookup_order",
        "description": "Look up an order by its numeric identifier.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    }
    instruction = "Output the final confirmation code in digits only."
    return [
        Case("arithmetic", "synthetic", [audio_message(arithmetic.read_bytes())], "42"),
        Case("correction", "synthetic", [audio_message(correction.read_bytes(), instruction)], "9872"),
        Case("multi-turn", "synthetic", [
            audio_message(introduction.read_bytes()),
            {"role": "assistant", "content": "I'll remember."},
            audio_message(recall.read_bytes()),
        ], "Juniper"),
        Case("tool", "synthetic", [audio_message(tool.read_bytes())],
             {"name": function["name"], "arguments": {"order_id": "812"}},
             [{"type": "function", "function": function}]),
        *[Case(name, "synthetic", [audio_message((folder / f"{name}.wav").read_bytes())], "42")
          for name in ["noise-8db", "window-boundary"]],
    ]


CHOICE_INSTRUCTION = "Answer the spoken multiple-choice question with only A, B, C, or D."


def ranked_positions(row_count, seed):
    return sorted(range(row_count), key=lambda index: hashlib.sha256(f"{seed}:{index}".encode()).digest())


def voicebench_cases(path, limit, seed, reference_text=False, *, exclude_seed=None, exclude_count=0):
    import pyarrow.parquet as parquet

    source = parquet.ParquetFile(path)
    row_count = source.metadata.num_rows
    if not 0 <= exclude_count < row_count:
        raise ValueError("VoiceBench exclusion count is outside the dataset.")
    if limit < 1 or limit > row_count - exclude_count:
        raise ValueError(f"VoiceBench sample size must be between 1 and {row_count - exclude_count}.")
    # Hash row positions so every run selects the same cases without loading the full file.
    excluded = set(ranked_positions(row_count, exclude_seed)[:exclude_count]) if exclude_count else set()
    positions = [index for index in ranked_positions(row_count, seed) if index not in excluded]
    selected = set(positions[:limit])
    index = 0
    columns = ["prompt" if reference_text else "audio", "reference"]
    for batch in source.iter_batches(columns=columns, batch_size=16):
        for row in batch.to_pylist():
            if index in selected:
                expected = row["reference"].upper().strip()
                if expected not in {"A", "B", "C", "D"}:
                    raise ValueError(f"VoiceBench row {index} has an invalid answer key.")
                if reference_text:
                    message = {"role": "user", "content": f"{CHOICE_INSTRUCTION}\n\n{row['prompt'].strip()}"}
                else:
                    audio = row["audio"]["bytes"]
                    if audio is None or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
                        raise ValueError(f"VoiceBench row {index} has no embedded WAV.")
                    message = audio_message(audio, CHOICE_INSTRUCTION)
                yield Case(f"openbookqa-{index}", "voicebench-openbookqa", [message], expected)
            index += 1


def tool_score(message, expected):
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        return False
    function = calls[0].get("function", {})
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (TypeError, ValueError):
        return False
    return {"name": function.get("name"), "arguments": arguments} == expected


def score(case, message):
    if case.tools:
        return tool_score(message, case.expected)
    response = (message.get("content") or "").strip()
    return response.rstrip(".").casefold() == case.expected.casefold()


def selected_choice(response):
    option = (response or "").strip("*() .\n\t").upper()
    return option if option in {"A", "B", "C", "D"} else None


def transcribe(endpoint, model, wav, timeout):
    boundary = uuid4().hex
    fields = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
        'Content-Type: audio/wav\r\n\r\n'
    )
    payload = fields.encode() + wav + f"\r\n--{boundary}--\r\n".encode()
    try:
        with open_inference(endpoint, "/v1/audio/transcriptions", timeout, data=payload,
                            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}) as response:
            body = json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(f"Transcription failed with HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}") from exc
    transcript = body.get("text")
    if not isinstance(transcript, str):
        raise RuntimeError(f"Transcription returned no text: {json.dumps(body)[:500]}")
    return transcript.strip()


def run_case(endpoint, model, case, max_tokens, timeout, asr_model):
    if asr_model is None:
        return complete(endpoint, model, case, max_tokens, timeout)

    started = time.monotonic()
    messages, transcripts = [], []
    for message in case.messages:
        content = message["content"]
        if isinstance(content, str):
            messages.append(message)
            continue
        text = []
        for part in content:
            if part["type"] == "text":
                text.append(part["text"])
            else:
                wav = base64.b64decode(part["input_audio"]["data"])
                transcript = transcribe(endpoint, asr_model, wav, timeout)
                transcripts.append(transcript)
                text.append(transcript)
        messages.append({**message, "content": "\n\n".join(text)})
    asr_seconds = time.monotonic() - started
    result = complete(endpoint, model, replace(case, messages=messages), max_tokens, timeout)
    result.update(transcripts=transcripts, asr_seconds=asr_seconds, chat_seconds=result["seconds"],
                  seconds=time.monotonic() - started)
    return result


def complete(endpoint, model, case, max_tokens, timeout, *, response_format=None):
    payload = {"model": model, "messages": case.messages, "temperature": 0, "max_tokens": max_tokens}
    if case.tools:
        payload["tools"] = case.tools
    if case.tool_choice is not None:
        payload["tool_choice"] = case.tool_choice
    if response_format is not None:
        payload["response_format"] = response_format
    body_bytes = json.dumps(payload).encode()
    started = time.monotonic()
    try:
        with open_inference(endpoint, "/v1/chat/completions", timeout, data=body_bytes,
                            headers={"Content-Type": "application/json"}) as response:
            body = json.load(response)
            status = response.status
    except error.HTTPError as exc:
        details = exc.read().decode(errors="replace")
        if exc.code == 500:
            try:
                failure = json.loads(details)
            except json.JSONDecodeError:
                pass
            else:
                if is_generation_error(failure):
                    raise ChatGenerationError(f"{case.id}: HTTP {exc.code} {details[:500]}") from exc
        raise RuntimeError(f"{case.id}: HTTP {exc.code} {details[:500]}") from exc
    if not body.get("choices"):
        failure_type = ChatGenerationError if is_generation_error(body) else RuntimeError
        raise failure_type(f"{case.id}: HTTP {status} returned no choices: {json.dumps(body)[:500]}")
    choice = body["choices"][0]
    result = {
        "id": case.id,
        "suite": case.suite,
        "expected": case.expected,
        "passed": score(case, choice["message"]),
        "message": choice["message"],
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage"),
        "seconds": time.monotonic() - started,
    }
    if case.suite == "voicebench-openbookqa":
        result["selected_option"] = selected_choice(choice["message"].get("content"))
        result["passed"] = result["selected_option"] == case.expected
    return result


def compact_decision(args, case, *, include_baseline):
    from spoken_router import assess

    encoded = next(part["input_audio"]["data"] for part in case.messages[0]["content"] if part["type"] == "input_audio")
    started = time.monotonic()
    transcript = transcribe(args.endpoint, args.asr_model, base64.b64decode(encoded), args.timeout)

    def ask(prompt):
        text_case = replace(case, messages=[{"role": "user", "content": prompt}])
        response = complete(args.endpoint, args.model, text_case, args.max_tokens, args.timeout)
        return response["message"].get("content")

    decision = assess(transcript, ask)
    result = {
        "id": case.id, "route": "small" if decision.answer is not None else "fallback",
        "reason": decision.reason, "answer": decision.answer, "transcript": transcript,
        "forward": decision.forward, "reversed": decision.reversed,
        "seconds": time.monotonic() - started,
    }
    if include_baseline:
        result.update(expected=case.expected, baseline=selected_choice(ask(f"{CHOICE_INSTRUCTION}\n\n{transcript}")))
    return result


def run_router(args, case, *, compare_all):
    result = compact_decision(args, case, include_baseline=compare_all)
    escalate = result["route"] == "fallback"
    if escalate or compare_all:
        fallback = complete(args.fallback_endpoint, args.fallback_model, case, args.max_tokens, args.timeout)
        if escalate:
            result["answer"] = fallback["selected_option"]
            result["seconds"] += fallback["seconds"]
        if compare_all:
            result["fallback"] = fallback["selected_option"]
    return result


def evaluate_router(args):
    if args.route_audio:
        case = Case("clip", "voicebench-openbookqa", [audio_message(args.route_audio.read_bytes(), CHOICE_INSTRUCTION)], "")
        print(json.dumps(run_router(args, case, compare_all=False), indent=2))
        return

    cases = list(voicebench_cases(args.voicebench_parquet, args.limit, args.seed,
                                 exclude_seed=args.exclude_seed, exclude_count=args.exclude_count))
    run_router(args, cases[0], compare_all=True)
    rows = []
    for case in cases:
        row = run_router(args, case, compare_all=True)
        rows.append(row)
        print(f"{case.id}: {row['route']} ({row['reason']})", file=sys.stderr, flush=True)

    summary = {
        "total": len(rows),
        "small_only_requests": sum(row["route"] == "small" for row in rows),
        "fallback_requests": sum(row["route"] == "fallback" for row in rows),
        "correct": sum(row["answer"] == row["expected"] for row in rows),
        "compact_baseline_correct": sum(row["baseline"] == row["expected"] for row in rows),
        "sov_baseline_correct": sum(row["fallback"] == row["expected"] for row in rows),
        "format_only_small_requests": sum(row["forward"] is not None for row in rows),
        "format_only_correct": sum((row["forward"] or row["fallback"]) == row["expected"] for row in rows),
        "routing_oracle_correct": sum(
            row["expected"] in (row["forward"], row["fallback"]) for row in rows
        ),
        "fallback_recovered": sum(
            row["route"] == "fallback" and row["baseline"] != row["expected"] == row["answer"] for row in rows
        ),
        "fallback_regressed": sum(
            row["route"] == "fallback" and row["baseline"] == row["expected"] != row["answer"] for row in rows
        ),
        "median_routed_seconds": statistics.median(row["seconds"] for row in rows),
    }
    with args.voicebench_parquet.open("rb") as source:
        fixture_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    report = {
        "fixture_sha256": fixture_sha256, "seed": args.seed,
        "exclude_seed": args.exclude_seed, "exclude_count": args.exclude_count,
        "small_model": args.model, "asr_model": args.asr_model, "fallback_model": args.fallback_model,
        "summary": summary, "cases": rows,
    }
    with args.output.open("x") as destination:
        json.dump(report, destination, indent=2)
        destination.write("\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True, help="Exact model ID exposed by the endpoint")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--audio-input", choices=["inline", "file"],
                        help="Send inline WAV by default, or a local file URL for native Nemotron Omni")
    inputs.add_argument("--asr-model", help="Transcribe with the named model on the same server before chat")
    inputs.add_argument("--reference-text", action="store_true", help="Send VoiceBench's reference prompt as text")
    parser.add_argument("--output", type=Path, help="New JSON report file")
    parser.add_argument("--voicebench-parquet", type=Path, help="Pinned VoiceBench OpenBookQA parquet")
    parser.add_argument("--limit", type=int, default=48, help="Number of VoiceBench questions")
    parser.add_argument("--seed", type=int, default=27, help="Seed for selecting VoiceBench rows")
    parser.add_argument("--exclude-seed", type=int, default=27, help="Seed of the router's development split")
    parser.add_argument("--exclude-count", type=int, help="Leave out this many development clips (default: 48 for routing)")
    parser.add_argument("--synthetic", action="store_true", help="Include the macOS synthetic speech tests")
    parser.add_argument("--fallback-endpoint", help="Enable spoken multiple-choice routing to a SOV chat endpoint")
    parser.add_argument("--fallback-model", default="omni-chat-sov-omni-1-mini-mixed")
    parser.add_argument("--route-audio", type=Path, help="Route one WAV and print the result as JSON")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=120, help="Timeout in seconds per request")
    args = parser.parse_args()
    if args.exclude_count is None:
        args.exclude_count = 48 if args.fallback_endpoint else 0
    if args.max_tokens < 1 or args.timeout < 1:
        parser.error("--max-tokens and --timeout must be positive.")
    if args.output and args.output.exists():
        parser.error(f"Report already exists: {args.output}")
    if args.route_audio and (not args.fallback_endpoint or args.voicebench_parquet or args.synthetic or args.output):
        parser.error("--route-audio needs a fallback endpoint and prints a single result to stdout.")
    if args.fallback_endpoint:
        if not args.asr_model or args.synthetic or not (args.route_audio or (args.voicebench_parquet and args.output)):
            parser.error("Routing needs --asr-model and a single WAV or a VoiceBench split and report path.")
        evaluate_router(args)
        return
    if not args.synthetic and args.voicebench_parquet is None:
        parser.error("Select --synthetic, --voicebench-parquet, or both.")
    if args.output is None:
        parser.error("Evaluation needs --output.")
    if args.reference_text and args.synthetic:
        parser.error("--reference-text requires VoiceBench-only cases.")
    input_kind = args.audio_input
    if args.reference_text:
        input_kind = "reference-text"
    elif args.asr_model:
        input_kind = "asr"
    elif input_kind is None:
        input_kind = "file" if args.model == "omni-chat-nemotron3-nano-30b-a3b-bf16" else "inline"
    file_audio = input_kind == "file"
    if file_audio and urlsplit(args.endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("File audio requires a loopback endpoint on the same machine.")

    with tempfile.TemporaryDirectory(prefix="sov-omni-eval-") as directory:
        cases = synthetic_cases(Path(directory)) if args.synthetic else []
        if args.voicebench_parquet:
            cases.extend(voicebench_cases(args.voicebench_parquet, args.limit, args.seed, args.reference_text,
                                         exclude_seed=args.exclude_seed, exclude_count=args.exclude_count))
        if file_audio:
            use_file_audio(cases, Path(directory))
        # Warm the endpoint and model before recording request latency.
        run_case(args.endpoint, args.model, cases[0], args.max_tokens, args.timeout, args.asr_model)
        results = []
        for case in cases:
            result = run_case(args.endpoint, args.model, case, args.max_tokens, args.timeout, args.asr_model)
            results.append(result)
            print(f"{case.id}: {'pass' if result['passed'] else 'fail'}", file=sys.stderr, flush=True)

    suites = {}
    for suite in dict.fromkeys(row["suite"] for row in results):
        rows = [row for row in results if row["suite"] == suite]
        suites[suite] = {
            "passed": sum(row["passed"] for row in rows),
            "total": len(rows),
            "median_request_seconds": statistics.median(row["seconds"] for row in rows),
        }
        if suite == "voicebench-openbookqa":
            suites[suite]["invalid_answers"] = sum(row["selected_option"] is None for row in rows)
        if args.asr_model:
            for stage in ("asr", "chat"):
                suites[suite][f"median_{stage}_seconds"] = statistics.median(row[f"{stage}_seconds"] for row in rows)
    dataset_sha256 = None
    if args.voicebench_parquet:
        with args.voicebench_parquet.open("rb") as source:
            dataset_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    report = {
        "model": args.model,
        "host": platform.platform(),
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "audio_input": input_kind,
        "asr_model": args.asr_model,
        "voicebench_seed": args.seed if args.voicebench_parquet else None,
        "voicebench_parquet_sha256": dataset_sha256,
        "suites": suites,
        "cases": results,
    }
    with args.output.open("x") as destination:
        json.dump(report, destination, indent=2)
        destination.write("\n")
    print(json.dumps(suites, indent=2))


if __name__ == "__main__":
    main()
