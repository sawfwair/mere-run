#!/usr/bin/env python3
"""Compare a small-first voice router with SOV-Omni on paired human speech."""

from __future__ import annotations

import argparse
import array
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
from urllib.parse import urlsplit
import wave

from spoken_correction_router import POLICY, compact_reply_instruction


spec = spec_from_file_location("qualify_sov_omni", Path(__file__).with_name("qualify-sov-omni.py"))
api = module_from_spec(spec)
sys.modules[spec.name] = api
spec.loader.exec_module(api)

SEED = 43
SNR_DB = 8
FIELDS = ("action", "object", "location")
TOOL_NAME = "dispatch_home_command"
COMMAND_TOOL = {"type": "function", "function": {"name": TOOL_NAME}}
CONDITIONS = ("clean", "rain-8db")
QA_PROMPTS = (
    "Answer the spoken question with the shortest factual answer only.",
    "Give only the name, number, date, or short fact that answers this question. "
    "If you cannot determine an answer, say unknown.",
)
COMMAND_PROMPTS = (
    "Use dispatch_home_command to process the spoken command. Call it once. "
    "Use none for a location or object the command leaves unspecified.",
    "Determine the requested change, the target, and the room from the command. "
    "Emit a single dispatch_home_command call. Use none if no room or target is specified.",
)
UNKNOWN = {"", "unknown", "unclear", "unanswerable", "i don't know", "i do not know", "not enough information"}
DIGITS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(), map(str, range(13))))


@dataclass(frozen=True)
class Recording:
    id: str
    task: str
    group: str
    reference_text: str
    expected: str | dict[str, str]
    audio: bytes = b""


def load_audio_rows(source, selected):
    offset = 0
    for batch in source.iter_batches(columns=["audio"], batch_size=16):
        for index in selected.keys() & range(offset, offset + batch.num_rows):
            selected[index] = replace(selected[index], audio=batch[0][index - offset].as_py()["bytes"])
        offset += batch.num_rows
    return list(selected.values())


def questions(source, accent, used, count):
    rows = source.read(columns=["prompt", "reference"]).to_pylist()
    selected = {}
    for index in api.ranked_positions(len(rows), f"{SEED}-{accent}"):
        question = rows[index]["prompt"]
        answer = rows[index]["reference"]
        if question in used or answer.casefold() in UNKNOWN:
            continue
        used.add(question)
        selected[index] = Recording(f"sd-qa-{accent}-{index}", "question", accent, question, answer)
        if len(selected) == count:
            return load_audio_rows(source, selected)
    raise ValueError(f"Not enough distinct questions for accent {accent}.")


def commands(source, count, seed=SEED, excluded=frozenset()):
    features = json.loads(source.schema_arrow.metadata[b"huggingface"])["info"]["features"]
    labels = {field: features[field]["names"] for field in FIELDS}
    rows = source.read(columns=["speaker_id", "text", *FIELDS]).to_pylist()
    ranked = [index for index in api.ranked_positions(len(rows), seed) if f"fsc-{index}" not in excluded]
    selected, speakers, transcripts = {}, set(), set()
    for action_index, action in enumerate(labels["action"]):
        candidates = [index for index in ranked if rows[index]["action"] == action_index]
        for _ in range(count):
            available = [index for index in candidates if rows[index]["text"].casefold() not in transcripts]
            if not available:
                raise ValueError(f"Not enough distinct phrasings for {action}.")
            index = min(available, key=lambda index: rows[index]["speaker_id"] in speakers)
            row = rows[index]
            speakers.add(row["speaker_id"])
            transcripts.add(row["text"].casefold())
            expected = {field: labels[field][row[field]] for field in FIELDS}
            selected[index] = Recording(
                f"fsc-{index}", "command", row["speaker_id"], row["text"], expected,
            )
    return load_audio_rows(source, selected), labels


def pcm(wav):
    with wave.open(io.BytesIO(wav), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono 16 kHz PCM16 audio.")
        return array.array("h", source.readframes(source.getnframes()))


def clean_audio(data, path):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "pipe:0",
         "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(path)],
        input=data, check=True,
    )
    return path.read_bytes()


def add_noise(clean, noise, recording_id):
    signal = pcm(clean)
    offset = int.from_bytes(hashlib.sha256(recording_id.encode()).digest()[:4], "big") % len(noise)
    background = [noise[(offset + index) % len(noise)] for index in range(len(signal))]
    ratio = math.sqrt(sum(value * value for value in signal) / sum(value * value for value in background))
    ratio /= 10 ** (SNR_DB / 20)
    mixture = [speech + ratio * rain for speech, rain in zip(signal, background)]
    peak = max(map(abs, mixture))
    gain = min(1, 32767 / peak)
    output = io.BytesIO()
    with wave.open(output, "wb") as destination:
        destination.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        destination.writeframes(array.array("h", (round(value * gain) for value in mixture)).tobytes())
    return output.getvalue()


def normalize(answer):
    answer = unicodedata.normalize("NFKC", answer or "").casefold().replace("’", "'")
    answer = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer)
    answer = re.sub(r"[^\w'.-]+", " ", answer).strip(" .'-")
    answer = re.sub(r"^(?:a|an|the)\s+", "", answer)
    return DIGITS.get(answer, answer)


def answer_key(message, labels):
    if labels is None:
        answer = normalize(message.get("content"))
        return None if answer in UNKNOWN or message.get("tool_calls") else answer

    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        return None
    function = calls[0].get("function", {})
    if function.get("name") != TOOL_NAME:
        return None
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (TypeError, ValueError):
        return None
    if not isinstance(arguments, dict) or set(arguments) != set(FIELDS):
        return None
    if not all(arguments[field] in labels[field] for field in FIELDS):
        return None
    return arguments


def expected_key(recording):
    return recording.expected if recording.task == "command" else normalize(recording.expected)


def tool_schema(labels):
    descriptions = {
        "action": "The action requested by the speaker. Turning a device on is activate and turning it off is deactivate. "
                  "Raising or lowering a setting is increase or decrease. Use change language for language changes and "
                  "bring when the speaker requests an item.",
        "object": "The target named by the speaker. Use none when the target is unspecified.",
        "location": "The room explicitly named by the speaker. Use none when no room is named.",
    }
    return [{"type": "function", "function": {
        "name": TOOL_NAME,
        "description": "Dispatch a spoken home-control instruction.",
        "parameters": {
            "type": "object",
            "properties": {field: {"type": "string", "enum": labels[field], "description": descriptions[field]}
                           for field in FIELDS},
            "required": list(FIELDS),
            "additionalProperties": False,
        },
    }}]


def evaluate(args, recording, condition, wav, command_labels, pool):
    is_command = recording.task == "command"
    labels = command_labels if is_command else None
    tools = tool_schema(labels) if is_command else None
    prompts = COMMAND_PROMPTS if is_command else QA_PROMPTS
    reference = {"name": TOOL_NAME, "arguments": recording.expected} if is_command else recording.expected
    case = api.Case(f"{recording.id}-{condition}", f"human-voice-{recording.task}", [], reference, tools)
    sov_case = replace(case, messages=[api.audio_message(wav, prompts[0])])
    baseline = pool.submit(api.complete, args.sov_endpoint, args.sov_model, sov_case, args.max_tokens, args.timeout)
    transcript = api.transcribe(args.small_endpoint, args.asr_model, wav, args.timeout)
    responses, answers = [], []
    if transcript:
        for prompt in prompts:
            text_case = replace(case, messages=[{"role": "user", "content": f"{prompt}\n\n{transcript}"}])
            result = api.complete(args.small_endpoint, args.small_model, text_case, args.max_tokens, args.timeout)
            responses.append(result["message"])
            answers.append(answer_key(result["message"], labels) if result["finish_reason"] != "length" else None)
    sov_result = baseline.result()
    sov = sov_result["message"]
    sov_answer = answer_key(sov, labels) if sov_result["finish_reason"] != "length" else None
    small, check = answers if answers else (None, None)
    accepted = small is not None and small == check
    expected = expected_key(recording)
    return {
        "id": case.id, "task": recording.task, "group": recording.group, "condition": condition,
        "reference_text": recording.reference_text, "expected": recording.expected, "transcript": transcript,
        "small_responses": responses, "small_answer": small, "check_answer": check,
        "sov_response": sov, "sov_answer": sov_answer,
        "route": "small" if accepted else "sov",
        "small_correct": small == expected, "sov_correct": sov_answer == expected,
        "routed_correct": (small if accepted else sov_answer) == expected,
    }


def evaluate_native(args, recording, condition, path, command_labels, pool):
    labels = command_labels if recording.task == "command" else None
    tools = tool_schema(labels) if labels is not None else None
    index = f"{recording.id}-{condition}"
    key = {"name": TOOL_NAME, "arguments": recording.expected} if tools else recording.expected
    tool_choice = COMMAND_TOOL if tools is not None else None
    prompt = {"role": "system", "content": POLICY["replyInstruction"]}
    audio = {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": path.resolve().as_uri()}}]}
    case = api.Case(index, recording.task, [prompt, audio], key, tools, tool_choice)
    baseline = pool.submit(api.complete, args.sov_endpoint, args.sov_model, case, args.max_tokens, args.timeout)
    routed = api.native_voice_route(args, index, [{"audio": str(path.resolve())}], tools, tool_choice)
    baseline_reply = baseline.result()
    reply = routed["reply"]
    routed_message = {"content": reply["answer"], "tool_calls": reply.get("tool_calls")}
    if routed["route"] == "small":
        compact_message = routed_message
        compact_finish = reply.get("finish_reason")
    elif routed["transcripts"] and routed["transcripts"][0].strip():
        transcript = routed["transcripts"][0]
        text = {"role": "user", "content": transcript}
        text_prompt = prompt if tools else {
            "role": "system", "content": compact_reply_instruction(transcript, getattr(args, "native_policy", POLICY)),
        }
        compact = api.complete(args.small_endpoint, args.small_model,
                               replace(case, messages=[text_prompt, text]), args.max_tokens, args.timeout)
        compact_message = compact["message"]
        compact_finish = compact.get("finish_reason")
    else:
        compact_message, compact_finish = {}, "transcription_unavailable"

    def key_if_complete(message, finish):
        return answer_key(message, labels) if finish != "length" else None

    expected = expected_key(recording)
    return {
        "id": index, "task": recording.task, "group": recording.group, "condition": condition,
        "reference_text": recording.reference_text, "expected": recording.expected,
        "small_response": compact_message, "sov_response": baseline_reply["message"], **routed,
        "small_correct": key_if_complete(compact_message, compact_finish) == expected,
        "sov_correct": key_if_complete(baseline_reply["message"], baseline_reply.get("finish_reason")) == expected,
        "routed_correct": key_if_complete(routed_message, reply.get("finish_reason")) == expected,
    }


def metrics(rows):
    retained = [row for row in rows if row["route"] == "small"]
    return {
        "requests": len(rows), "retained": len(retained),
        "retained_correct": sum(row["routed_correct"] for row in retained),
        **{field: sum(row[field] for row in rows) for field in ("small_correct", "sov_correct", "routed_correct")},
    }


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sd-qa-aus", type=Path)
    parser.add_argument("--sd-qa-ind-s", type=Path)
    parser.add_argument("--superb", type=Path, required=True)
    parser.add_argument("--rain", type=Path, required=True, help="Mono 16 kHz PCM16 WAV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--small-endpoint", default="http://127.0.0.1:18970")
    parser.add_argument("--sov-endpoint", default="http://127.0.0.1:18971")
    parser.add_argument("--small-model", default="text-chat-gemma4-12b-4bit")
    parser.add_argument("--asr-model", default="speech-asr-parakeet-tdt-0.6b-v3")
    parser.add_argument("--sov-model", default="omni-chat-sov-omni-1-mini-mixed")
    parser.add_argument("--questions-per-accent", type=int, default=12)
    parser.add_argument("--commands-per-action", type=int, default=4)
    parser.add_argument("--command-seed", type=int, default=SEED)
    parser.add_argument("--exclude-command-report", type=Path, help="Exclude recordings used in an earlier command report")
    parser.add_argument("--commands-only", action="store_true")
    parser.add_argument("--router-binary", type=lambda path: Path(path).resolve(),
                        help="Evaluate the native speech route command")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.router_binary is not None and any(
        getattr(args, name) != parser.get_default(name) for name in ("small_model", "asr_model", "sov_model")
    ):
        parser.error("Native routing uses the default compact, transcription, and SOV model IDs.")
    for endpoint in [args.small_endpoint, args.sov_endpoint]:
        if urlsplit(endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
            parser.error("Use loopback endpoints for both audio models.")
    if args.questions_per_accent < 1 or args.commands_per_action < 1:
        parser.error("Both per-group sample sizes must be positive.")
    if not args.commands_only and (args.sd_qa_aus is None or args.sd_qa_ind_s is None):
        parser.error("Supply both SD-QA fixtures unless using --commands-only.")

    fingerprint = api.native_router_fingerprint(args.router_binary) if args.router_binary is not None else None
    if args.router_binary is not None:
        policy = api.native_router_policy_path(args.router_binary)
        args.native_policy = json.loads(policy.read_text()) if policy.is_file() else POLICY
    import pyarrow.parquet as parquet

    used = set()
    spoken_questions = [] if args.commands_only else [
        *questions(parquet.ParquetFile(args.sd_qa_aus), "aus", used, args.questions_per_accent),
        *questions(parquet.ParquetFile(args.sd_qa_ind_s), "ind-s", used, args.questions_per_accent),
    ]
    excluded = frozenset()
    if args.exclude_command_report is not None:
        previous = json.loads(args.exclude_command_report.read_text())["cases"]
        excluded = frozenset(row["id"].removesuffix(f"-{row['condition']}") for row in previous if row["task"] == "command")
    spoken_commands, labels = commands(parquet.ParquetFile(args.superb), args.commands_per_action, args.command_seed, excluded)
    noise = pcm(args.rain.read_bytes())
    fixtures = {name: file_digest(path) for name in ("sd_qa_aus", "sd_qa_ind_s", "superb", "rain")
                if (path := getattr(args, name)) is not None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scratch = args.output.with_suffix(".clips")
    scratch.mkdir(exist_ok=True)
    rows = []
    with args.output.with_suffix(".jsonl").open("w") as log, ThreadPoolExecutor(max_workers=1) as pool:
        for recording in [*spoken_questions, *spoken_commands]:
            clean = clean_audio(recording.audio, scratch / f"{recording.id}.wav")
            mixed = add_noise(clean, noise, recording.id)
            for condition, wav in zip(CONDITIONS, [clean, mixed]):
                if args.router_binary is not None:
                    path = scratch / f"{recording.id}-{condition}.wav"
                    path.write_bytes(wav)
                    row = evaluate_native(args, recording, condition, path, labels, pool)
                else:
                    row = evaluate(args, recording, condition, wav, labels, pool)
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                print(f"{len(rows)} {row['id']} {row['route']} correct={row['routed_correct']}", flush=True)

    summary = {"all": metrics(rows)}
    summary.update({condition: metrics([row for row in rows if row["condition"] == condition])
                    for condition in CONDITIONS})
    for task in ("question", "command"):
        summary[task] = metrics([row for row in rows if row["task"] == task])
        for condition in CONDITIONS:
            summary[f"{task}-{condition}"] = metrics(
                [row for row in rows if row["task"] == task and row["condition"] == condition]
            )

    report = {"sample_seed": SEED, "noise_snr_db": SNR_DB, "fixture_sha256": fixtures,
              "command_sample_seed": args.command_seed, "excluded_commands": sorted(excluded),
              "models": {"small": args.small_model, "asr": args.asr_model, "sov": args.sov_model},
              "max_tokens": args.max_tokens, "command_tool_schema": tool_schema(labels), "summary": summary, "cases": rows}
    if fingerprint is not None:
        api.verify_native_router(args.router_binary, fingerprint)
        report.update(fingerprint)
        report["command_tool_choice"] = COMMAND_TOOL
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
