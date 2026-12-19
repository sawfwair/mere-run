#!/usr/bin/env python3
"""Compare a compact speech router with SOV-Omni on recorded conversations."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import re
import secrets
from shutil import copyfile
import socket
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unicodedata import normalize
from urllib.parse import urlsplit
import wave

import spoken_correction_router as correction
import portable_voice_qualification as portable


spec = spec_from_file_location("qualify_sov_omni", Path(__file__).with_name("qualify-sov-omni.py"))
api = module_from_spec(spec)
sys.modules[spec.name] = api
spec.loader.exec_module(api)

REVISION = "90ea11040fd05f41cf433b90f97ada45d847c500"
SEED = 27
DEFAULT_MAX_TOKENS = 512
COMPACT_MODEL = "text-chat-gemma4-12b-4bit"
ASR_MODEL = "speech-asr-parakeet-tdt-0.6b-v3"
SOV_MODEL = "omni-chat-sov-omni-1-mini-mixed"
NATIVE_HARNESS_VERSION = 3
CHECKPOINT_SUFFIXES = {".json", ".safetensors", ".jinja", ".model", ".vocab", ".txt", ".tiktoken"}
CHAT_RUNTIME_FIELDS = (
    "engine", "engineOverride", "kvCacheMode", "maxContextTokens", "maxTokens", "temperature", "topP", "minP",
)
AXES = ("INFERENCE_MEMORY", "INSTRUCTION_RETENTION", "SELF_COHERENCE", "VOICE_EDITING", "AUDIO_CUE")
INDEPENDENT_DATASET = "independent-human-voice"
INDEPENDENT_MINIMUM = 150
INDEPENDENT_TAGS = {"open_ended_question", "spoken_command", "interruption", "background_audio"}
EVALUATION_PLAN = "evaluation-plan.json"
BLIND_GRADING_RULES = (
    "Use the original recordings, ordered conversation history, and fixed binary rubric.",
    "Grade the shuffled answers with the model identities and answer key withheld.",
    "Assign identical answers identical marks for the same conversation.",
)
COMPACT_DEVICE_BYTES = 8 * 1024**3
ENVIRONMENT = re.compile(r"\b(?:background|noise|jackhammer|rain|barking|siren|music|birdsong|thunder)\b", re.I)
EXPLICIT_CUE = re.compile(
    r"\b(?:background (?:noise|sound|music)|(?:what|identify|recognize) (?:was |is )?"
    r"(?:that |the )?(?:sound|noise)|(?:can|could|did|do) you hear|"
    r"(?:tone|accent) (?:in|of) (?:my|the|his|her|their) voice|"
    r"how (?:do|did|does) (?:I|he|she|it|they) sound|hear (?:that|it|the noise))\b", re.I,
)
REPLY_LENGTH = " Be concise. Aim for at most 180 words unless the user requests a different length."
PRIMARY = (
    "Answer the final user turn naturally, following the conversation history and all active instructions." + REPLY_LENGTH
)
CHECK = (
    "Continue the conversation as the assistant. Pay attention to corrections and instructions from previous turns, "
    "and answer the most recent request directly." + REPLY_LENGTH
)
VERIFIER = (
    "Compare these two candidate assistant replies to a transcribed conversation. Reply YES only if both replies "
    "answer the final request, follow the same material constraints and corrections, and agree on all important "
    "facts and requested details. Differences in wording are fine. Reply NO if either answer is incomplete, depends "
    "on a sound absent from the transcript, or if you cannot tell. Return exactly YES or NO."
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def select(index, per_axis, seed=SEED, excluded=frozenset(), *, axes=AXES):
    if per_axis is not None and per_axis < 2:
        raise ValueError("Use at least two conversations per axis to cover both types of audio cues.")
    cues = set((index / "metadata/audio-cue-im.txt").read_text().split())
    records = {}
    for path in index.glob("index-*.json"):
        for entry in json.loads(path.read_text())["rows"]:
            records[entry["row_idx"]] = entry["row"]
    groups = {axis: [] for axis in AXES}
    for position, row in records.items():
        if row["id"] in excluded:
            continue
        group = "AUDIO_CUE" if row["id"] in cues else row["axis"]
        groups[group].append((position, row))

    def rank(item):
        return hashlib.sha256(f"{seed}:{item[1]['id']}".encode()).digest()

    chosen = []
    for axis in axes:
        ranked = sorted(groups[axis], key=rank)
        if axis == "AUDIO_CUE" and per_axis is not None:
            environmental = [entry for entry in ranked if ENVIRONMENT.search(entry[1]["rubric"])]
            other = [entry for entry in ranked if not ENVIRONMENT.search(entry[1]["rubric"])]
            ranked = environmental[:per_axis // 2] + other
        if per_axis is not None and len(ranked) < per_axis:
            raise ValueError(f"Too few cases for {axis}.")
        chosen.extend((axis, position, row) for position, row in ranked[:per_axis])
    if not chosen:
        raise ValueError("No conversations remain in the selected groups.")
    return chosen, sorted(records)


def dataset_revision(value):
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("Use the full 40-character Audio MultiChallenge commit SHA.")
    return value


def audio_at_revision(url, revision):
    asset = urlsplit(url)
    parts = asset.path.split("/")
    if asset.scheme != "https":
        return False
    if asset.netloc == "datasets-server.huggingface.co":
        return len(parts) > 9 and parts[:7] == ["", "cached-assets", "ScaleAI", "audiomc", "--", revision, "--"]
    if asset.netloc == "huggingface.co":
        return len(parts) > 6 and parts[:6] == ["", "datasets", "ScaleAI", "audiomc", "resolve", revision]
    return False


def pcm_recording(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError(f"Expected 16 kHz mono PCM recording: {path}")
        frames = wav.readframes(wav.getnframes())
        if len(frames) != 2 * wav.getnframes() or not frames:
            raise ValueError(f"Empty or incomplete PCM recording: {path}")
        return hashlib.sha256(frames).hexdigest(), round(wav.getnframes() / wav.getframerate(), 3)


def prepare(directory, per_axis, seed=SEED, *, axes=AXES, revision=REVISION, exclude_fixtures=None):
    earlier_manifest = None
    excluded = frozenset()
    if exclude_fixtures is not None:
        earlier_manifest = exclude_fixtures.read_bytes()
        excluded = frozenset(case["id"] for case in json.loads(earlier_manifest)["cases"])
    selected, indexed_rows = select(directory, per_axis, seed, excluded, axes=axes)
    fixtures, downloads = [], []
    clips = directory / "clips"
    clips.mkdir(exist_ok=True)
    for axis, position, row in selected:
        turns = []
        for number in range(1, 9):
            assets = row[f"user_turn_{number}_audio"]
            if not assets:
                break
            url = assets[0]["src"]
            if not audio_at_revision(url, revision):
                raise ValueError(f"Unexpected Audio MultiChallenge asset source or revision for row {position}.")
            name = f"{row['id']}-{number}.wav"
            if revision != REVISION:
                name = f"{revision}-{name}"
            downloads.append((url, clips / name))
            turns.append({
                "reference_text": row[f"user_turn_{number}_transcript"],
                "assistant_text": row.get(f"assistant_turn_{number}_transcript"),
                "audio": name,
            })
        if len(turns) < 2 or not all(turn["assistant_text"] for turn in turns[:-1]):
            raise ValueError(f"Incomplete conversation {row['id']}.")
        fixtures.append({"id": row["id"], "row": position, "axis": axis, "turns": turns,
                         "rubric": json.loads(row["rubric"])})

    def download(item):
        url, wav = item
        if wav.exists():
            return
        raw = wav.with_suffix(".source")
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--output", raw, url], check=True)
        temporary = wav.with_suffix(".partial.wav")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", raw,
                        "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", temporary], check=True)
        temporary.replace(wav)
        raw.unlink()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, downloads))
    for fixture in fixtures:
        for turn in fixture["turns"]:
            path = clips / turn["audio"]
            turn["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            turn["pcm_sha256"], turn["seconds"] = pcm_recording(path)
    manifest = {"revision": revision, "seed": seed, "indexed_rows": indexed_rows,
                "excluded_ids": sorted(excluded), "cases": fixtures}
    if earlier_manifest is not None:
        manifest["excluded_fixtures_sha256"] = hashlib.sha256(earlier_manifest).hexdigest()
    write_json(directory / "fixtures.json", manifest)
    print(f"Prepared {len(fixtures)} conversations and {len(downloads)} user recordings.", flush=True)


def independent_fixtures(source):
    data = source.read_bytes()
    package = json.loads(data)
    cases = package["cases"]
    if package["dataset"] != INDEPENDENT_DATASET or not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty independent human voice manifest.")

    root = source.resolve().parent
    fixtures, inputs = [], []
    identities, wave_hashes, dialogues = set(), set(), set()
    for number, case in enumerate(cases, 1):
        identity, axis, speaker, tags = (case[key] for key in ("id", "axis", "speaker", "tags"))
        if not isinstance(identity, str) or not identity.strip() or identity in identities:
            raise ValueError(f"Expected a unique conversation ID: {identity!r}.")
        identities.add(identity)
        if axis not in AXES or not isinstance(speaker, str) or not speaker.strip():
            raise ValueError(f"Expected a benchmark axis and anonymous speaker ID: {identity}.")
        if not isinstance(tags, list) or any(not isinstance(tag, str) or tag not in INDEPENDENT_TAGS for tag in tags):
            raise ValueError(f"Invalid independent benchmark tags: {identity}.")
        rubric = case["rubric"]
        if not isinstance(rubric, list) or not rubric or any(
            not isinstance(item, str) or not item.strip() for item in rubric
        ):
            raise ValueError(f"Expected a nonempty binary grading rubric: {identity}.")
        turns = case["turns"]
        if not isinstance(turns, list) or len(turns) < 3:
            raise ValueError(f"Expected at least three recorded user turns: {identity}.")
        prepared = []
        for offset, turn in enumerate(turns, 1):
            reference, reply, digest = (turn[key] for key in ("reference_text", "assistant_text", "sha256"))
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"Missing reference transcript: {identity} turn {offset}.")
            if offset == len(turns):
                if reply is not None:
                    raise ValueError(f"The last user turn must have no saved assistant reply: {identity}.")
            elif not isinstance(reply, str) or not reply.strip():
                raise ValueError(f"Missing prior assistant reply: {identity} turn {offset}.")
            if not isinstance(turn["audio"], str):
                raise ValueError(f"Expected a relative audio path: {identity} turn {offset}.")
            original = Path(turn["audio"])
            clip = (root / original).resolve()
            if original.is_absolute() or not clip.is_relative_to(root):
                raise ValueError(f"Audio paths must stay within the source manifest directory: {identity} turn {offset}.")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in wave_hashes:
                raise ValueError(f"Expected a distinct WAV with a pinned SHA-256: {identity} turn {offset}.")
            wave_hashes.add(digest)
            name = f"{number:04d}-{offset:02d}.wav"
            prepared.append({"audio": name, "reference_text": reference, "assistant_text": reply, "sha256": digest})
            inputs.append((clip, prepared[-1]))
        fixture = {"id": identity, "row": number - 1, "axis": axis, "speaker": speaker, "tags": tags,
                   "turns": prepared, "rubric": rubric}
        dialogue = reference_user_turns(fixture)
        if not dialogue or dialogue in dialogues:
            raise ValueError(f"Expected distinct spoken dialogue: {identity}.")
        dialogues.add(dialogue)
        fixtures.append(fixture)
    return hashlib.sha256(data).hexdigest(), fixtures, inputs


def prepare_independent(directory, source, exclude_fixtures):
    if directory.exists():
        raise ValueError("Use a new output directory for the independent benchmark.")
    revision, fixtures, inputs = independent_fixtures(source)
    earlier = exclude_fixtures.read_bytes()
    earlier_cases = json.loads(earlier)["cases"]
    excluded = {case["id"] for case in earlier_cases}
    if excluded.intersection(case["id"] for case in fixtures):
        raise ValueError("The independent manifest reuses earlier conversation IDs.")
    if recording_hashes(earlier_cases) & recording_hashes(fixtures):
        raise ValueError("The independent manifest reuses earlier recordings.")
    earlier_dialogues = {sequence for case in earlier_cases if (sequence := reference_user_turns(case))}
    if any(reference_user_turns(case) in earlier_dialogues for case in fixtures):
        raise ValueError("The independent manifest reuses earlier spoken dialogue.")
    earlier_pcm = {turn["pcm_sha256"] for case in earlier_cases for turn in case.get("turns", []) if "pcm_sha256" in turn}

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary) / "prepared"
        clips = staged / "clips"
        clips.mkdir(parents=True)
        seen_pcm = set()
        for original, turn in inputs:
            copyfile(original, clips / turn["audio"])
            verified_recording(staged, turn, compare_pcm=False)
            pcm, seconds = pcm_recording(clips / turn["audio"])
            if pcm in seen_pcm or pcm in earlier_pcm:
                raise ValueError(f"The independent manifest reuses recording samples: {original}.")
            seen_pcm.add(pcm)
            turn.update(pcm_sha256=pcm, seconds=seconds)
        write_json(staged / "fixtures.json", {
            "dataset": INDEPENDENT_DATASET, "revision": revision, "excluded_ids": sorted(excluded),
            "excluded_fixtures_sha256": hashlib.sha256(earlier).hexdigest(), "cases": fixtures,
        })
        staged.rename(directory)


def history(fixture, user_message, prompt):
    messages = [{"role": "system", "content": prompt}]
    for index, turn in enumerate(fixture["turns"]):
        messages.append(user_message(index, turn))
        if index + 1 < len(fixture["turns"]):
            messages.append({"role": "assistant", "content": turn["assistant_text"]})
    return messages


def ask(args, fixture, messages, *, sov=False, max_tokens=None, response_format=None):
    model = args.sov_model if sov else args.small_model
    endpoint = args.sov_endpoint if sov else args.small_endpoint
    case = api.Case(fixture["id"], fixture["axis"], messages, "")
    result = api.complete(endpoint, model, case, max_tokens or args.max_tokens, args.timeout,
                          response_format=response_format)
    return {"answer": (result["message"].get("content") or "").strip(),
            "finish_reason": result["finish_reason"], "seconds": result["seconds"]}


def ask_compact(args, fixture, messages, policy):
    final = correction.transcript_for_compact_reply(messages[-1]["content"], policy)
    messages = [*messages[:-1], {**messages[-1], "content": final}]
    instruction = policy.get("structuredReplyInstruction")
    if instruction and len(fixture["turns"]) > 1 and args.max_tokens >= DEFAULT_MAX_TOKENS:
        payload = json.dumps(messages[1:], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        try:
            structured = ask(args, fixture, [{"role": "system", "content": instruction}, {"role": "user", "content": payload}],
                             response_format={"type": "json_object"})
        except api.ChatGenerationError:
            structured = None
        if structured is not None and structured["finish_reason"] != "length":
            try:
                parsed = json.loads(structured["answer"])
                answer = parsed["answer"]
            except (json.JSONDecodeError, KeyError, TypeError):
                answer = None
            if isinstance(answer, str) and answer.strip():
                reply = {**structured, "answer": answer.strip()}
                dialogue, constraints = messages[1:], parsed.get("constraints")
                reply = repair_reply_length(args, fixture, dialogue, policy, constraints, reply)
                return repair_reply_pronouns(args, fixture, dialogue, policy, constraints, reply)
    return ask(args, fixture, messages)


def verified_reply_length(dialogue, policy, constraints):
    pattern = policy.get("exactWordCountPattern")
    if not pattern or not isinstance(constraints, list) or not all(isinstance(rule, str) for rule in constraints):
        return None
    names = {word: index for index, word in enumerate(policy["shortWordCountNames"], 1)}

    def counts(text):
        tokens = re.findall(pattern, text, re.I)
        values = set()
        for token in tokens:
            number = token.lstrip("0") or "0"
            value = int(number) if len(number) <= 2 and number.isascii() and number.isdigit() else names.get(token.lower())
            values.add(value)
        return values

    requested = set().union(*(counts(rule) for rule in constraints))
    if len(requested) != 1:
        return None
    (count,) = requested
    spoken = next((values for message in reversed(dialogue)
                   if message["role"] == "user" and (values := counts(message["content"]))), set())
    return count if count is not None and 1 <= count <= len(names) and spoken == requested else None


def word_count(text):
    return len(re.findall(r"[^\W_]+(?:[’'-][^\W_]+)*", normalize("NFC", text)))


def repair_reply_length(args, fixture, dialogue, policy, constraints, reply):
    count = verified_reply_length(dialogue, policy, constraints)
    if count is None or word_count(reply["answer"]) == count:
        return reply
    instruction = policy["rewriteWordCountInstruction"].replace("{count}", str(count))
    payload = json.dumps({"request": dialogue[-1]["content"], "draft": reply["answer"]},
                         ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": payload}]
    try:
        revised = ask(args, fixture, messages, max_tokens=128)
    except (OSError, RuntimeError):
        return reply
    if revised["finish_reason"] != "length" and word_count(revised["answer"]) == count:
        return revised
    list_instruction = policy["listedWordCountInstruction"].replace("{count}", str(count))
    list_messages = [{"role": "system", "content": list_instruction}, messages[1]]
    try:
        revised = ask(args, fixture, list_messages, max_tokens=128, response_format={"type": "json_object"})
        words = json.loads(revised["answer"])["words"]
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return reply
    if revised["finish_reason"] == "length" or not isinstance(words, list) or not all(isinstance(word, str) for word in words):
        return reply
    answer = " ".join(words).strip()
    return {**revised, "answer": answer} if word_count(answer) == count else reply


def verified_pronoun_rule(dialogue, rule, constraints):
    if not isinstance(constraints, list) or not all(isinstance(note, str) for note in constraints):
        return False
    if not any(re.search(rule["noted"], note, re.I) for note in constraints):
        return False
    for message in reversed(dialogue):
        if message["role"] == "user":
            for passage in reversed(correction.SENTENCE_BREAK.split(message["content"])):
                text = passage.strip()
                if re.search(rule["withdrawn"], text, re.I):
                    return False
                if re.search(rule["spoken"], text, re.I):
                    return True
    return False


def repair_reply_pronouns(args, fixture, dialogue, policy, constraints, reply):
    rule = policy.get("pronounRule")
    if not rule:
        return reply
    forbidden = set(rule["words"])

    def contains_pronouns(text):
        return not forbidden.isdisjoint(re.findall(r"[^\W_]+", normalize("NFC", text).lower()))

    draft = reply["answer"]
    if not contains_pronouns(draft) or not verified_pronoun_rule(dialogue, rule, constraints):
        return reply
    count = verified_reply_length(dialogue, policy, constraints)
    data = {"draft": draft, "forbidden_words": sorted(forbidden)}
    if count is not None:
        data["required_word_count"] = count
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    messages = [{"role": "system", "content": rule["instruction"]}, {"role": "user", "content": payload}]
    try:
        revised = ask(args, fixture, messages)
    except (OSError, RuntimeError):
        return reply
    text = revised["answer"]
    if (revised["finish_reason"] == "length" or not text or contains_pronouns(text)
            or re.findall(r"[0-9]+", text) != re.findall(r"[0-9]+", draft)
            or (count is not None and word_count(text) != count)):
        return reply
    return revised


def route_reason(transcripts, primary, second, agreement):
    if any(not transcript.strip() for transcript in transcripts):
        return "empty_transcript"
    if any(EXPLICIT_CUE.search(transcript) for transcript in transcripts):
        return "explicit_audio_cue"
    if any(not reply["answer"] or reply["finish_reason"] == "length" for reply in (primary, second)):
        return "incomplete_answer"
    return "agreement" if agreement.strip().upper() == "YES" else "disagreement"


def evaluate(args, fixture, pool):
    paths = [(args.directory / "clips" / turn["audio"]).resolve() for turn in fixture["turns"]]

    def audio_message(index, _):
        return {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": paths[index].as_uri()}}]}

    def text_message(index, _):
        return {"role": "user", "content": transcripts[index]}

    sov = pool.submit(ask, args, fixture, history(fixture, audio_message, PRIMARY), sov=True)
    transcripts = [api.transcribe(args.small_endpoint, args.asr_model, path.read_bytes(), args.timeout)
                   for path in paths]
    conversation = history(fixture, text_message, PRIMARY)
    primary = ask(args, fixture, conversation)
    second = ask(args, fixture, history(fixture, text_message, CHECK))
    verification = [
        {"role": "system", "content": VERIFIER},
        {"role": "user", "content": json.dumps({
            "conversation": conversation[1:], "candidate_a": primary["answer"], "candidate_b": second["answer"],
        }, ensure_ascii=False)},
    ]
    agreement = ask(args, fixture, verification, max_tokens=16)["answer"]
    reason = route_reason(transcripts, primary, second, agreement)
    return {"id": fixture["id"], "axis": fixture["axis"], "transcripts": transcripts,
            "primary": primary, "second": second, "agreement": agreement,
            "route": "small" if reason == "agreement" else "sov", "reason": reason, "sov": sov.result()}


def route_conversation(args, turns, directory, pool=None):
    """Route a recorded conversation, optionally collecting both baseline replies."""
    paths = [(directory / turn["audio"]).resolve() for turn in turns]
    conversation = {"id": "recorded-conversation", "axis": "audio-conversation", "turns": turns}

    def audio_message(index, _):
        return {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": paths[index].as_uri()}}]}

    def answer_sov():
        return ask(args, conversation, history(conversation, audio_message, PRIMARY), sov=True)

    def detector_reply(instruction, dialogue, max_tokens):
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": dialogue}]
        reply = ask(args, conversation, messages, max_tokens=max_tokens)
        return "" if reply["finish_reason"] == "length" else reply["answer"]

    baseline = pool.submit(answer_sov) if pool is not None else None
    transcripts = [api.transcribe(args.small_endpoint, args.asr_model, path.read_bytes(), args.timeout)
                   for path in paths]
    prompt = correction.compact_reply_instruction(transcripts[-1], turn_count=len(transcripts))
    messages = history(conversation, lambda index, _: {"role": "user", "content": transcripts[index]}, prompt)
    decision = correction.assess(
        messages[1:], lambda dialogue: detector_reply(correction.DETECTOR_PROMPT, dialogue, 96),
        lambda dialogue: detector_reply(correction.EARLIER_EDIT_PROMPT, dialogue, 16),
    )
    primary = ask_compact(args, conversation, messages, correction.POLICY) if decision.keep_small or baseline is not None else None
    reason = decision.reason
    if decision.keep_small and (not primary["answer"] or primary["finish_reason"] == "length"):
        reason = "incomplete_answer"
    route = "small" if decision.keep_small and reason != "incomplete_answer" else "sov"
    result = {"transcripts": transcripts, "detector": asdict(decision), "route": route, "reason": reason}
    if baseline is not None:
        return {**result, "primary": primary, "sov": baseline.result()}
    chosen = primary if route == "small" else answer_sov()
    return {**result, **chosen}


def live_route(args):
    manifest = args.directory
    turns = json.loads(manifest.read_text())["turns"]
    if not turns or not all(turn.get("assistant_text") for turn in turns[:-1]):
        raise ValueError("Provide an audio path for each user turn and assistant_text after every prior user turn.")
    turns = [{"audio": turn["audio"], "assistant_text": turn.get("assistant_text")} for turn in turns]
    print(json.dumps(route_conversation(args, turns, manifest.parent), ensure_ascii=False, indent=2))


def evaluate_native(args, fixture, pool):
    baseline = pool.submit(direct_sov, args, fixture)
    native = api.native_voice_route(args, fixture["id"], recorded_turns(args.directory, fixture))
    reply = native.pop("reply")
    if len(native["transcripts"]) == len(fixture["turns"]):
        prompt = correction.compact_reply_instruction(native["transcripts"][-1], args.native_policy,
                                                       turn_count=len(native["transcripts"]))
        messages = history(fixture, lambda index, _: {
            "role": "user", "content": native["transcripts"][index],
        }, prompt)
        primary = ask_compact(args, fixture, messages, args.native_policy)
    else:
        primary = {"answer": "", "finish_reason": "transcription_unavailable", "seconds": 0}
    return {"id": fixture["id"], "axis": fixture["axis"], **native, "primary": primary,
            "sov": baseline.result(), "router": reply}


def recorded_turns(directory, fixture):
    clips = (directory / "clips").resolve()
    return [{"audio": str(clips / turn["audio"]), "assistant_text": turn["assistant_text"]} for turn in fixture["turns"]]


def direct_sov(args, fixture):
    clips = (args.directory / "clips").resolve()
    messages = history(fixture, lambda _, turn: {
        "role": "user",
        "content": [{"type": "audio_url", "audio_url": {"url": (clips / turn["audio"]).as_uri()}}],
    }, PRIMARY)
    return ask(args, fixture, messages, sov=True)


def router_answer_key(row):
    selected = "primary" if row["route"] == "small" else "sov"
    if "router" not in row:
        return selected
    for model in (selected, "sov" if selected == "primary" else "primary"):
        if row["router"]["answer"] == row[model]["answer"]:
            return model
    return "router"


def grading_labels(row, seed=None):
    models = {"primary", "sov", router_answer_key(row)}
    prefix = f"{seed}:{row['id']}" if seed is not None else row["id"]
    order = sorted(models, key=lambda model: hashlib.sha256(f"{prefix}:{model}".encode()).digest())
    return dict(zip("ABC", order))


def grading_entry(fixture, row, labels):
    return {
        "id": fixture["id"], "axis": fixture["axis"], "rubric": fixture["rubric"],
        "history": history(fixture, lambda _, turn: {"role": "user", "content": turn["reference_text"]}, PRIMARY)[1:],
        "answers": {label: row[model]["answer"] for label, model in labels.items()},
    }


def runtime_json(endpoint, route, timeout):
    with api.open_inference(endpoint, route, timeout) as response:
        return json.load(response)


def runtime_process(status):
    process = status.get("process") or {}
    pid, started_at = process.get("processID"), process.get("startedAt")
    if type(pid) is not int or pid < 1 or not isinstance(started_at, (int, float)):
        raise ValueError("The model server did not report its process ID and start time.")
    return pid, started_at


def chat_checkpoint(status, identity):
    for model in status["models"]:
        if model["id"] == identity and model.get("ready") and model.get("installPath"):
            runtime = {key: model[key] for key in CHAT_RUNTIME_FIELDS if key in model}
            if cache := model.get("prefixKVCache"):
                runtime["prefixKVCache"] = {key: cache[key] for key in ("enabled", "maxEntries")}
            return Path(model["installPath"]), runtime
    raise ValueError(f"The benchmark server did not report a ready checkpoint for {identity}.")


def chat_token_limits(endpoint, identity, timeout):
    model = runtime_json(endpoint, f"/v1/models/{identity}", timeout)
    return {key: model[key] for key in ("max_input_tokens", "max_tokens")}


def file_identity(path):
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    return resolved, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class NativeRouterSnapshot:
    """Check the executable and bundled policy used for each native request."""

    def __init__(self, binary):
        self.binary = binary
        self.policy = api.native_router_policy_path(binary)
        self.files = self.file_identities()
        self.fingerprint = api.native_router_fingerprint(binary)
        self.verify()

    def file_identities(self):
        return file_identity(self.binary), file_identity(self.policy) if self.policy.is_file() else None

    def verify(self):
        try:
            unchanged = self.file_identities() == self.files
        except FileNotFoundError:
            unchanged = False
        if not unchanged:
            raise ValueError("The native executable or its bundled routing policy changed during evaluation.")


def checkpoint_files(identity, root):
    files = {}
    for path in sorted(root.iterdir()):
        if path.suffix in CHECKPOINT_SUFFIXES and path.is_file():
            files[path.name] = file_identity(path)
    if "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise ValueError(f"Missing config or SafeTensors weights for benchmark model {identity}: {root}")
    return files


def checkpoint_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hash_checkpoint_files(files):
    manifest = {}
    for name, (resolved, _, _, size, _, _) in files.items():
        with resolved.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        manifest[name] = {"bytes": size, "sha256": digest}
    return manifest


class NativeCheckpoints:
    """Observe the server processes and the checkpoint files they report."""

    def __init__(self, args, warmup, *, include_compact=True, include_sov=True):
        self.args = args
        self.locations = []
        if include_compact:
            self.locations.append((args.small_model, args.small_endpoint))
        if include_sov:
            self.locations.append((args.sov_model, args.sov_endpoint))
        processes, models = self.observe()
        if include_compact and args.asr_model not in models:
            api.transcribe(args.small_endpoint, args.asr_model, warmup.read_bytes(), args.timeout)
            processes, models = self.observe()
        if include_compact and args.asr_model not in models:
            raise ValueError(f"The compact server did not report a ready checkpoint for {args.asr_model}.")
        self.processes = processes
        self.models = models
        self.limits = {identity: chat_token_limits(endpoint, identity, args.timeout) for identity, endpoint in self.locations}
        self.files = {identity: checkpoint_files(identity, root) for identity, (root, _) in models.items()}
        self.manifest = {
            identity: {"runtime": {**runtime, **self.limits.get(identity, {})},
                       "files": hash_checkpoint_files(self.files[identity])}
            for identity, (_, runtime) in models.items()
        }
        self.verify()

    def observe(self):
        args = self.args
        states, models, processes = {}, {}, []
        for identity, endpoint in self.locations:
            if endpoint not in states:
                states[endpoint] = runtime_json(endpoint, "/runtime/status", args.timeout)
            state = states[endpoint]
            processes.append(runtime_process(state))
            models[identity] = chat_checkpoint(state, identity)
            if identity == args.small_model:
                for sidecar in state["sidecars"]["residents"]:
                    if sidecar["kind"] == "transcription" and sidecar.get("ready") and sidecar.get("modelPath"):
                        if sidecar.get("modelID") != args.asr_model:
                            raise ValueError(f"The compact server's ready transcription model is not {args.asr_model}.")
                        models[args.asr_model] = Path(sidecar["modelPath"]), {"variant": sidecar.get("variant")}
        return tuple(processes), models

    def verify(self):
        processes, models = self.observe()
        if processes != self.processes:
            raise ValueError("A benchmark server restarted during the run. Resume to verify the checkpoints again.")
        # The transcription sidecar may leave memory after its idle timeout.
        for identity, (root, _) in self.models.items():
            if (models.get(identity, self.models[identity]) != self.models[identity]
                    or checkpoint_files(identity, root) != self.files[identity]):
                raise ValueError(f"The checkpoint or runtime options changed during the run for {identity}.")


def verify_checkpoint_rows(settings, generations):
    if settings.get("native_harness_version", 0) < NATIVE_HARNESS_VERSION:
        return None
    checkpoints = settings.get("checkpoints", {})
    models = {settings["small_model"], settings["asr_model"], settings["sov_model"]}
    if checkpoints.keys() != models:
        raise ValueError("The saved native run is missing its checkpoint manifest.")
    portable_run = settings.get("compact_runtime") == portable.KIND
    if "compact_runtime" in settings and (not portable_run or settings.get("native_evaluation_mode") != "sequential"):
        raise ValueError("Portable checkpoints require the sequential qualification harness.")
    for identity, checkpoint in checkpoints.items():
        files = checkpoint["files"]
        bad_files = any(type(record["bytes"]) is not int or record["bytes"] < 0
                        or not re.fullmatch("[0-9a-f]{64}", record["sha256"]) for record in files.values())
        if portable_run and identity == settings["small_model"]:
            portable.verify_checkpoint(checkpoint)
        elif "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
            bad_files = True
        if bad_files:
            raise ValueError(f"Invalid checkpoint file manifest for {identity}.")
    digest = checkpoint_digest(checkpoints)
    for row in generations:
        if row.get("checkpoints_sha256") != digest:
            raise ValueError(f"The saved checkpoint manifest does not match the generated replies for {row['id']}.")
    return digest


def verify_sequential_evidence(directory, settings, generations):
    if settings.get("native_evaluation_mode") != "sequential":
        return
    evidence = directory / "serial-evidence"

    def checked_file(path, expected):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Sequential evaluation evidence changed: {path.name}.")
        return json.loads(data)

    receipt = json.loads((evidence / "replay-receipt.json").read_bytes())
    sealed = checked_file(evidence / "compact-receipt.json", receipt["capture_sha256"])
    final = checked_file(evidence / "final-settings.json", receipt["settings_sha256"])
    initial = checked_file(evidence / "compact.json", sealed["settings_sha256"])
    frozen = {key: value for key, value in settings.items() if key != "checkpoints"}
    if final != settings or initial["settings"] != frozen:
        raise ValueError("The sequential evaluation used different frozen settings.")
    portable_run = settings.get("compact_runtime") == portable.KIND
    fixtures = {case["id"]: case for case in json.loads((directory / "fixtures.json").read_bytes())["cases"]} if portable_run else {}
    for index, (row, capture_sha, replay_sha) in enumerate(zip(
        generations, sealed["captures_sha256"], receipt["replays_sha256"], strict=True,
    ), 1):
        name = f"{index:06}.json"
        captured = checked_file(evidence / "compact" / name, capture_sha)
        replayed = checked_file(evidence / "replay" / name, replay_sha)
        if (captured["id"] != row["id"] or replayed["id"] != row["id"]
                or replayed["capture_sha256"] != capture_sha or replayed["result"] != row):
            raise ValueError(f"The sequential capture and final reply do not match for {row['id']}.")
        if portable_run:
            stages = captured["portable_operations"]
            portable.verify_stages(fixtures[row["id"]], stages, row["transcripts"])
            if len(stages) != len(captured["compact_requests"]):
                raise ValueError(f"The portable stages and compact requests disagree for {row['id']}.")


def benchmark_settings(args, fixture_path):
    sources = [Path(module) for module in (__file__, api.__file__, correction.__file__)]
    settings = {
        "fixtures_sha256": hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
        "harness_sha256": {source.name: hashlib.sha256(source.read_bytes()).hexdigest() for source in sources},
        "small_model": args.small_model, "asr_model": args.asr_model, "sov_model": args.sov_model,
        "max_tokens": args.max_tokens, "request_timeout_seconds": args.timeout,
        "temperature": 0, "prompts": [PRIMARY, CHECK, VERIFIER],
    }
    if args.policy == "corrections":
        settings.update(policy=args.policy, prompts=[PRIMARY, correction.DETECTOR_PROMPT],
                        detector_sha256=hashlib.sha256(Path(correction.__file__).read_bytes()).hexdigest(),
                        policy_sha256=hashlib.sha256(correction.POLICY_PATH.read_bytes()).hexdigest())
    router = None
    if args.router_binary is not None:
        router = NativeRouterSnapshot(args.router_binary)
        args.native_policy = json.loads(router.policy.read_text()) if router.policy.is_file() else correction.POLICY
        settings.update(router.fingerprint)
        if "native_policy_sha256" in router.fingerprint:
            settings["policy_sha256"] = router.fingerprint["native_policy_sha256"]
        settings["native_harness_version"] = NATIVE_HARNESS_VERSION
        settings["release_transcription"] = getattr(args, "release_transcription", False)
        settings["verify_bystanders"] = getattr(args, "verify_bystanders", False)
    return settings, router


def use_sequential_evaluation(settings, source):
    settings["native_evaluation_mode"] = "sequential"
    settings["harness_sha256"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()


def freeze_evaluation(args):
    directory = args.directory
    fixture_path = directory / "fixtures.json"
    fixtures = json.loads(fixture_path.read_bytes())
    if fixtures.get("dataset") != INDEPENDENT_DATASET:
        raise ValueError("Prepare the independent human recordings before freezing the evaluation.")
    if any((directory / name).exists() for name in ("settings.json", "generations.jsonl", "serial-evidence")):
        raise ValueError("Freeze the evaluation in a prepared directory before calibration or generation begins.")
    verify_recordings(directory, fixtures["cases"], compare_pcm=True)
    settings, router = benchmark_settings(args, fixture_path)
    if router is None or "native_policy_sha256" not in settings:
        raise ValueError("Freeze the evaluation with the native router and its bundled policy.")
    router.verify()
    if args.sequential:
        use_sequential_evaluation(settings, Path(__file__).with_name("qualify-audio-multichallenge-serial.py"))
    reference_data = args.checkpoint_reference.read_bytes()
    reference = json.loads(reference_data)
    if "compact_runtime" in reference:
        portable.reference_settings(settings, reference_data, reference)
    settings["checkpoints"] = reference["checkpoints"]
    verify_checkpoint_rows(settings, [])
    plan = {"settings": settings, "grading_rules": list(BLIND_GRADING_RULES), "grading_seed": secrets.token_hex(32)}
    with TemporaryDirectory(dir=directory) as temporary:
        staged = Path(temporary) / EVALUATION_PLAN
        write_json(staged, plan)
        staged.chmod(0o600)
        (directory / EVALUATION_PLAN).hardlink_to(staged)
        return hashlib.sha256(staged.read_bytes()).hexdigest()


def evaluation_plan(directory, settings, *, require_started=False):
    file = directory / EVALUATION_PLAN
    if not file.is_file():
        if "evaluation_plan_sha256" in settings:
            raise ValueError("The run's frozen evaluation plan is missing.")
        return None
    if require_started and "evaluation_plan_sha256" not in settings:
        raise ValueError("The saved run did not start with the frozen evaluation plan.")
    data = file.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    plan = json.loads(data)
    if (settings.get("evaluation_plan_sha256", digest) != digest
            or plan["grading_rules"] != list(BLIND_GRADING_RULES)
            or not re.fullmatch(r"[0-9a-f]{64}", plan["grading_seed"])):
        raise ValueError("The frozen evaluation plan or grading rules changed.")
    expected = dict(plan["settings"])
    checkpoints = expected.pop("checkpoints")
    observed = {name: value for name, value in settings.items() if name not in {"checkpoints", "evaluation_plan_sha256"}}
    if observed != expected:
        raise ValueError("The fixtures, router, harness, or runtime options differ from the frozen evaluation plan.")
    if any(checkpoints.get(identity) != manifest for identity, manifest in settings.get("checkpoints", {}).items()):
        raise ValueError("The observed checkpoints or runtime settings differ from the frozen evaluation plan.")
    return digest, plan["grading_seed"]


def benchmark(args):
    fixture_path = args.directory / "fixtures.json"
    fixtures = json.loads(fixture_path.read_text())["cases"]
    settings, router = benchmark_settings(args, fixture_path)
    plan = evaluation_plan(args.directory, settings)
    seed = None
    if plan is not None:
        settings["evaluation_plan_sha256"], seed = plan
    settings_path = args.directory / "settings.json"
    saved = json.loads(settings_path.read_text()) if settings_path.exists() else None
    checkpoints = digest = None
    if saved is not None and {key: value for key, value in saved.items() if key != "checkpoints"} != settings:
        raise ValueError("The saved run uses different harness code, fixtures, prompts, or model settings.")
    verify_recordings(args.directory, fixtures)
    if router is not None:
        if not fixtures or not fixtures[0]["turns"]:
            raise ValueError("Provide at least one prepared recording for native checkpoint verification.")
        warmup = args.directory / "clips" / fixtures[0]["turns"][0]["audio"]
        checkpoints = NativeCheckpoints(args, warmup)
        settings["checkpoints"] = checkpoints.manifest
        if plan is not None:
            evaluation_plan(args.directory, settings)
        if saved is not None and saved.get("checkpoints") != checkpoints.manifest:
            raise ValueError("The saved run uses different checkpoint files or runtime options.")
    journal = args.directory / "generations.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    done = {row["id"]: row for row in rows}
    if len(done) != len(rows) or not done.keys() <= {fixture["id"] for fixture in fixtures}:
        raise ValueError("The saved generations contain duplicate or unexpected conversation IDs.")
    if checkpoints is not None:
        digest = verify_checkpoint_rows(settings, rows)
    write_json(settings_path, settings)
    with journal.open("a") as output, ThreadPoolExecutor(max_workers=1) as pool:
        for fixture in fixtures:
            if fixture["id"] in done:
                continue
            if router is not None:
                router.verify()
                row = evaluate_native(args, fixture, pool)
                checkpoints.verify()
                router.verify()
                row["checkpoints_sha256"] = digest
            elif args.policy == "corrections":
                turns = [{"audio": turn["audio"], "assistant_text": turn["assistant_text"]} for turn in fixture["turns"]]
                result = route_conversation(args, turns, args.directory / "clips", pool)
                row = {"id": fixture["id"], "axis": fixture["axis"], **result}
            else:
                row = evaluate(args, fixture, pool)
            print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
            done[row["id"]] = row
            print(f"{len(done)}/{len(fixtures)} {row['axis']} {row['id']} {row['route']} {row['reason']}", flush=True)

    if router is not None:
        api.verify_native_router(router.binary, router.fingerprint)
    packet, answer_map = [], {}
    for fixture in fixtures:
        row = done[fixture["id"]]
        labels = grading_labels(row, seed)
        packet.append(grading_entry(fixture, row, labels))
        answer_map[fixture["id"]] = labels
    write_json(args.directory / "grading-packet.json", packet)
    write_json(args.directory / "grading-key.json", answer_map)


def verified_recording(directory, turn, *, compare_pcm):
    clip = directory / "clips" / turn["audio"]
    with clip.open("rb") as recording:
        digest = hashlib.file_digest(recording, "sha256").hexdigest()
    if digest != turn["sha256"]:
        raise ValueError(f"Recording does not match the prepared fixture: {clip}")
    if not compare_pcm and "pcm_sha256" not in turn:
        return None
    pcm_digest, _ = pcm_recording(clip)
    if pcm_digest != turn.get("pcm_sha256", pcm_digest):
        raise ValueError(f"Recording samples do not match the prepared fixture: {clip}")
    return pcm_digest


def verify_recordings(directory, fixtures, *, compare_pcm=False):
    return {
        digest for fixture in fixtures for turn in fixture["turns"]
        if (digest := verified_recording(directory, turn, compare_pcm=compare_pcm)) is not None
    }


def archive_exclusions(directories, excluded_ids):
    archived = {}
    for directory in directories:
        fixtures = json.loads((directory / "fixtures.json").read_bytes())["cases"]
        for fixture in fixtures:
            identity = fixture["id"]
            turns = [{
                "reference_text": turn["reference_text"],
                "sha256": turn["sha256"],
                "pcm_sha256": verified_recording(directory, turn, compare_pcm=True),
            } for turn in fixture["turns"]]
            case = {"id": identity, "turns": turns}
            if archived.setdefault(identity, case) != case:
                raise ValueError(f"Conflicting prepared conversations: {identity}")
    for identity in excluded_ids:
        archived.setdefault(identity, {"id": identity})
    return {"cases": [archived[identity] for identity in sorted(archived)]}


def load_scoring_inputs(directory):
    manifest = (directory / "fixtures.json").read_bytes()
    generations = list(map(json.loads, (directory / "generations.jsonl").read_text().splitlines()))
    grades = json.loads((directory / "grades.json").read_text())
    key = json.loads((directory / "grading-key.json").read_text())
    settings = json.loads((directory / "settings.json").read_text())
    return manifest, generations, grades, key, settings


def paired_rubric_effects(rows, *, reference, candidate):
    comparisons = []
    for row in rows:
        before = row["scores"][reference]
        after = row["scores"][candidate]
        gained = sum(not old and new for old, new in zip(before, after, strict=True))
        lost = sum(old and not new for old, new in zip(before, after, strict=True))
        if gained and lost:
            outcome = "mixed"
        elif gained:
            outcome = "helped"
        elif lost:
            outcome = "hurt"
        else:
            outcome = "tied"
        comparisons.append({
            "id": row["id"], "reason": row.get("reason"), "outcome": outcome,
            "full_pass_delta": int(all(after)) - int(all(before)),
            "rubric_items_gained": gained, "rubric_items_lost": lost,
        })
    outcomes = Counter(case["outcome"] for case in comparisons)
    gained = sum(case["rubric_items_gained"] for case in comparisons)
    lost = sum(case["rubric_items_lost"] for case in comparisons)
    return {
        "reference": reference, "candidate": candidate,
        "conversations": len(comparisons),
        "outcomes": {name: outcomes[name] for name in ("helped", "hurt", "tied", "mixed")},
        "full_pass_delta": sum(case["full_pass_delta"] for case in comparisons),
        "rubric_item_delta": gained - lost, "rubric_items_gained": gained, "rubric_items_lost": lost,
        "cases": comparisons,
    }


def scoring_report(fixture_data, generations, grades, key, settings):
    raw = {row["id"]: row for row in generations}
    rows = []
    for fixture in fixture_data["cases"]:
        identity = fixture["id"]
        rubric = fixture["rubric"]
        if not isinstance(rubric, list) or not rubric or any(
            not isinstance(item, str) or not item.strip() for item in rubric
        ):
            raise ValueError(f"A conversation needs at least one nonblank rubric item: {identity}.")
        row = raw[identity]
        scores = {model: grades[identity][label] for label, model in key[identity].items()}
        for values in scores.values():
            if len(values) != len(rubric) or any(type(value) is not bool for value in values):
                raise ValueError(f"Invalid rubric grades for {identity}.")
        if row["primary"]["answer"] == row["sov"]["answer"] and scores["primary"] != scores["sov"]:
            raise ValueError(f"Identical replies have conflicting rubric grades for {identity}.")
        scores["router"] = scores[router_answer_key(row)]
        passed = {model: all(values) for model, values in scores.items()}
        if "detector" in row:
            cue_or_invalid = (row["detector"]["reason"] in {"empty_transcript", "explicit_audio_cue"}
                              or not row["primary"]["answer"] or row["primary"]["finish_reason"] == "length")
        else:
            cue_or_invalid = route_reason(row["transcripts"], row["primary"], row["primary"], "YES") != "agreement"
        cue_only = "sov" if cue_or_invalid else "primary"
        rows.append({**fixture, **row, "scores": scores, "cue_only_model": cue_only, "passed": passed})

    sov_requests = None
    if any("fallback_requests" in row for row in rows):
        for row in rows:
            count = row.get("fallback_requests")
            if type(count) is not int or count < 0 or (count > 0) != (row["route"] == "sov"):
                raise ValueError(f"Invalid fallback request count for {row['id']}.")
        attempts = sum(row["fallback_requests"] for row in rows)
        sov_requests = {"router": attempts, "always_sov": len(rows),
                        "router_retries": attempts - sum(row["route"] == "sov" for row in rows)}

    def metrics(cases):
        return {
            "conversations": len(cases), "kept_small": sum(row["route"] == "small" for row in cases),
            "kept_small_passed": sum(row["route"] == "small" and row["passed"]["router"] for row in cases),
            **{model: sum(row["passed"][model] for row in cases) for model in ("primary", "sov", "router")},
            "rubric_items": sum(len(row["rubric"]) for row in cases),
            "compact_items": sum(sum(row["scores"]["primary"]) for row in cases),
            "sov_items": sum(sum(row["scores"]["sov"]) for row in cases),
            "router_items": sum(sum(row["scores"]["router"]) for row in cases),
        }

    summary = {"all": metrics(rows), **{axis: metrics([row for row in rows if row["axis"] == axis]) for axis in AXES}}
    def replay(choices):
        return {
            "kept_small": sum(model == "primary" for model in choices),
            "passed": sum(row["passed"][model] for row, model in zip(rows, choices)),
            "rubric_items_passed": sum(sum(row["scores"][model]) for row, model in zip(rows, choices)),
        }

    replays = {
        "cue_only": replay([row["cue_only_model"] for row in rows]),
        "known_voice_edits": replay(["sov" if row["axis"] == "VOICE_EDITING" else "primary" for row in rows]),
    }
    timing = {}
    if "native_router_sha256" in settings and settings.get("native_evaluation_mode") != "sequential":
        for route in ("small", "sov"):
            cases = [row for row in rows if row["route"] == route]
            if not cases:
                continue
            timing[route] = {}
            for field in ("transcription_seconds", "detection_seconds", "total_seconds"):
                values = sorted(row[field] for row in cases)
                timing[route][field] = {"median": statistics.median(values),
                                        "p95": values[math.ceil(0.95 * len(values)) - 1], "count": len(values)}
    routing_effects = {
        "escalations_vs_always_compact": paired_rubric_effects(
            [row for row in rows if row["route"] == "sov"], reference="primary", candidate="router",
        ),
        "kept_compact_vs_always_compact": paired_rubric_effects(
            [row for row in rows if row["route"] == "small"], reference="primary", candidate="router",
        ),
        "always_sov_vs_kept_compact": paired_rubric_effects(
            [row for row in rows if row["route"] == "small"], reference="router", candidate="sov",
        ),
    }
    report = {**fixture_data, "settings": settings, "summary": summary, "offline_replays": replays,
              "routing_effects": routing_effects, "native_timings_with_concurrent_baseline": timing, "cases": rows}
    if sov_requests is not None:
        report["sov_requests"] = sov_requests
    if fixture_data.get("dataset") == INDEPENDENT_DATASET:
        report["voice_conditions"] = {tag: metrics([row for row in rows if tag in row["tags"]])
                                      for tag in sorted(INDEPENDENT_TAGS)}
    return report


def score(directory):
    manifest, generations, grades, key, settings = load_scoring_inputs(directory)
    fixture_data = json.loads(manifest)
    fixtures = fixture_data["cases"]
    if ("fixtures_sha256" in settings
            and settings["fixtures_sha256"] != hashlib.sha256(manifest).hexdigest()):
        raise ValueError("The prepared fixtures do not match the frozen run.")
    plan = evaluation_plan(directory, settings, require_started=True)
    verify_grading_packet(directory, fixtures, generations, grades, key, plan[1] if plan is not None else None,
                          require_native="native_router_sha256" in settings)
    verify_checkpoint_rows(settings, generations)
    verify_sequential_evidence(directory, settings, generations)
    verify_recordings(directory, fixtures)
    report = scoring_report(fixture_data, generations, grades, key, settings)
    write_json(directory / "report.json", report)
    print(json.dumps(report["summary"], indent=2))


def verify_grading_packet(directory, fixtures, generations, grades, key, seed=None, *, require_native=True):
    picked_ids = {fixture["id"] for fixture in fixtures}
    packet = json.loads((directory / "grading-packet.json").read_text())
    packets = {row["id"]: row for row in packet}
    raw = {row["id"]: row for row in generations}
    if (len(picked_ids) != len(fixtures) or len(raw) != len(generations) or len(packet) != len(packets)
            or any(ids != picked_ids for ids in (raw.keys(), packets.keys(), grades.keys(), key.keys()))):
        raise ValueError("Fixtures, generated replies, and grading files must cover the same unique conversation IDs.")
    for fixture in fixtures:
        identity = fixture["id"]
        row = raw[identity]
        if row["route"] not in ("small", "sov") or (require_native and "router" not in row):
            raise ValueError(f"Invalid routing result for {identity}.")
        labels = grading_labels(row, seed)
        if (key[identity] != labels or grades[identity].keys() != labels.keys()
                or packets[identity] != grading_entry(fixture, row, labels)):
            raise ValueError(f"The grading files do not match the generated replies and prepared fixture for {identity}.")


def recording_hashes(fixtures):
    return {turn["sha256"] for case in fixtures for turn in case.get("turns", [])}


def reference_user_turns(fixture):
    sequence = []
    for turn in fixture.get("turns", []):
        text = turn.get("reference_text")
        if not isinstance(text, str):
            return ()
        words = re.findall(r"[^\W_]+", normalize("NFKC", text).casefold())
        if not words:
            return ()
        sequence.append(tuple(words))
    return tuple(sequence) if len(sequence) >= 2 else ()


def compact_reply_signature(transcripts, reply):
    return {
        "transcripts_sha256": hashlib.sha256(json.dumps(transcripts, ensure_ascii=False).encode()).hexdigest(),
        "answer_sha256": hashlib.sha256(reply["answer"].encode()).hexdigest(),
        "finish_reason": reply["finish_reason"],
    }


def check_compact_device_profile(path, settings, generations):
    """Pair a compact-only hardware profile with the frozen quality run."""
    data = path.read_bytes()
    device = json.loads(data)
    servers = device["server_processes"]
    if set(servers) != {"compact"}:
        raise ValueError("Use a compact-only hardware profile with SOV offline.")
    compact = servers["compact"]
    models = (settings["small_model"], settings["asr_model"])
    checkpoints = {model: settings["checkpoints"][model] for model in models}
    if compact["model"] != models[0] or device["checkpoints"] != checkpoints:
        raise ValueError("The hardware profile used different compact checkpoints or runtime settings.")
    for field in ("native_router_sha256", "native_policy_sha256", "fixtures_sha256", "max_tokens",
                  "release_transcription", "verify_bystanders"):
        if device[field] != settings[field]:
            raise ValueError(f"The hardware profile and quality run disagree on {field}.")

    rows = device["runs"]
    cases = {row["id"]: row for row in generations}
    latencies = []
    output_mismatches = set()
    for row in rows:
        identity = row["id"]
        route = row["routed"]
        case = cases.get(identity)
        if case is None or case["route"] != "small" or route["route"] != "small":
            raise ValueError(f"The hardware profile needs a compact route from the frozen quality run for {identity}.")
        latency = route["end_to_end_seconds"]
        if type(latency) not in (int, float) or not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"Invalid hardware profile latency for {identity}.")
        latencies.append(latency)
        signature = compact_reply_signature(case["transcripts"], case["router"])
        if any(route[field] != value for field, value in signature.items()):
            output_mismatches.add(identity)
    workload_ids = list(dict.fromkeys(row["id"] for row in rows))
    if device["warmup_id"] not in workload_ids:
        raise ValueError("The hardware profile needs measured compact routes and their warmup conversation.")

    samples = [device["memory_before_warmup"]["compact"], *(row["memory_after"] for row in rows),
               device["memory_after"]["compact"]]
    peaks = [sample["lifetime_peak_physical_footprint_bytes"] for sample in samples]
    pid = compact["pid"]
    if (type(pid) is not int or pid <= 0 or any(sample["pid"] != pid for sample in samples)
            or any(type(peak) is not int or peak <= 0 for peak in peaks) or peaks != sorted(peaks)):
        raise ValueError("The hardware profile needs ordered lifetime memory peaks from the compact server PID.")

    warmup = device.get("warmup_route", {})
    client_peaks = [warmup.get(api.ROUTER_CLIENT_PEAK), *(row["routed"].get(api.ROUTER_CLIENT_PEAK) for row in rows)]
    client_peak = path_peak = None
    if any(peak is not None for peak in client_peaks):
        if warmup.get("route") != "small" or any(type(peak) is not int or peak <= 0 for peak in client_peaks):
            raise ValueError("The hardware profile needs router client memory for warmup and every measured route.")
        warmup_id = device["warmup_id"]
        case = cases[warmup_id]
        signature = compact_reply_signature(case["transcripts"], case["router"])
        if any(warmup.get(field) != value for field, value in signature.items()):
            output_mismatches.add(warmup_id)
        client_peak = max(client_peaks)
        path_peak = peaks[-1] + client_peak

    return {"profile_sha256": hashlib.sha256(data).hexdigest(),
            "hardware_model": device["host_memory"]["hardware_model"], "machine_bytes": device["machine_bytes"],
            "peak_physical_footprint_bytes": peaks[-1], "output_mismatch_ids": sorted(output_mismatches),
            api.ROUTER_CLIENT_PEAK: client_peak, "compact_path_peak_upper_bound_bytes": path_peak,
            "workload_ids": workload_ids, "warmup_id": device["warmup_id"],
            "measured_routes": len(rows), "median_end_to_end_seconds": statistics.median(latencies),
            "p95_end_to_end_seconds": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1]}


def qualify(directory, router_binary, earlier_fixtures, minimum_conversations, *, revision=REVISION,
            independent_source=None, compact_device_profile=None, evaluation_plan_sha256=None):
    manifest, generations, grades, key, settings = load_scoring_inputs(directory)
    fixture_data = json.loads(manifest)
    fixtures = fixture_data["cases"]
    if independent_source is None:
        if fixture_data.get("dataset") == INDEPENDENT_DATASET:
            raise ValueError("Use --independent-manifest to qualify independent human recordings explicitly.")
    else:
        revision, expected, _ = independent_fixtures(independent_source)
        pinned = [{**case, "turns": [
            {key: value for key, value in turn.items() if key not in {"pcm_sha256", "seconds"}}
            for turn in case["turns"]
        ]} for case in fixtures]
        if fixture_data.get("dataset") != INDEPENDENT_DATASET or pinned != expected:
            raise ValueError("The prepared fixtures differ from the pinned independent manifest.")
        minimum_conversations = max(minimum_conversations, INDEPENDENT_MINIMUM)
    if fixture_data["revision"] != revision or settings["fixtures_sha256"] != hashlib.sha256(manifest).hexdigest():
        raise ValueError("The prepared fixtures do not match the frozen run or dataset revision.")
    if (settings.get("policy") != "corrections"
            or (settings["small_model"], settings["asr_model"], settings["sov_model"]) != (COMPACT_MODEL, ASR_MODEL, SOV_MODEL)):
        raise ValueError("Qualification requires the native compact router and the independent SOV-Omni Mixed baseline.")
    fingerprint = {name: settings[name] for name in ("native_router_sha256", "native_policy_sha256")}
    api.verify_native_router(router_binary, fingerprint)
    plan = evaluation_plan(directory, settings, require_started=True)
    if evaluation_plan_sha256 is not None and (plan is None or plan[0] != evaluation_plan_sha256):
        raise ValueError("The evaluation plan does not match the checksum recorded before the run.")
    verify_grading_packet(directory, fixtures, generations, grades, key, plan[1] if plan is not None else None)
    checkpoints_sha256 = verify_checkpoint_rows(settings, generations)
    verify_sequential_evidence(directory, settings, generations)
    if independent_source is not None and checkpoints_sha256 is None:
        raise ValueError("Independent qualification needs the frozen native checkpoint manifest.")
    earlier_manifest = earlier_fixtures.read_bytes()
    earlier_sha256 = hashlib.sha256(earlier_manifest).hexdigest()
    default_exclusion_sha256 = earlier_sha256 if independent_source is None else None
    excluded_sha256 = fixture_data.get("excluded_fixtures_sha256", default_exclusion_sha256)
    if excluded_sha256 != earlier_sha256:
        raise ValueError("The earlier fixtures do not match the exclusion manifest frozen at preparation.")
    earlier = json.loads(earlier_manifest)["cases"]
    earlier_pcm_hashes = {turn["pcm_sha256"] for case in earlier for turn in case.get("turns", []) if "pcm_sha256" in turn}
    checked_pcm_hashes = verify_recordings(
        directory, fixtures, compare_pcm=independent_source is not None or bool(earlier_pcm_hashes),
    )
    report = scoring_report(fixture_data, generations, grades, key, settings)
    summary = report["summary"]["all"]
    earlier_ids = {case["id"] for case in earlier}
    fixture_ids = {case["id"] for case in fixtures}
    excluded = set(fixture_data["excluded_ids"])
    overlaps = sorted(fixture_ids & (earlier_ids | excluded))
    missing_exclusions = sorted(earlier_ids - excluded)
    earlier_recordings = recording_hashes(earlier)
    reused_recordings = sorted(recording_hashes(fixtures) & earlier_recordings)
    reused_pcm = sorted(checked_pcm_hashes & earlier_pcm_hashes)
    earlier_dialogues = {sequence for case in earlier if (sequence := reference_user_turns(case))}
    reused_dialogues = sorted(case["id"] for case in fixtures if reference_user_turns(case) in earlier_dialogues)
    observed = summary["conversations"]
    required_compact = observed - observed // 5
    checks = {
        "disjoint_holdout": not (overlaps or missing_exclusions or reused_recordings or reused_pcm or reused_dialogues),
        "minimum_conversations": observed >= minimum_conversations,
        "compact_coverage": summary["kept_small"] >= required_compact,
        "full_conversation_parity": summary["router"] >= summary["sov"],
        "rubric_item_parity": summary["router_items"] >= summary["sov_items"],
    }
    if independent_source is not None:
        checks["frozen_evaluation_plan"] = evaluation_plan_sha256 is not None
        checks["unique_recording_samples"] = len(checked_pcm_hashes) == sum(len(case["turns"]) for case in fixtures)
        checks["axis_and_voice_coverage"] = (
            {case["axis"] for case in fixtures} == set(AXES)
            and {tag for case in fixtures for tag in case["tags"]} == INDEPENDENT_TAGS
        )
    device_report = None
    if compact_device_profile is not None:
        if checkpoints_sha256 is None:
            raise ValueError("Device qualification needs the frozen native checkpoint manifest.")
        if settings.get("compact_runtime") == portable.KIND:
            profile_data = compact_device_profile.read_bytes()
            device_report = portable.verify_profile(json.loads(profile_data), settings, fixtures, generations)
            device_report["profile_sha256"] = hashlib.sha256(profile_data).hexdigest()
        else:
            device_report = check_compact_device_profile(compact_device_profile, settings, generations)
        path_peak = device_report["compact_path_peak_upper_bound_bytes"]
        hardware_model = device_report["hardware_model"].strip().casefold()
        checks.update(
            compact_device_hardware=(device_report["machine_bytes"] == COMPACT_DEVICE_BYTES
                                     and bool(hardware_model) and not hardware_model.startswith("virtualmac")),
            compact_device_peak=device_report["peak_physical_footprint_bytes"] <= COMPACT_DEVICE_BYTES,
            compact_device_path_peak=path_peak is not None and path_peak <= COMPACT_DEVICE_BYTES,
            compact_device_output=not device_report.get("output_mismatch_ids"),
        )
    elif independent_source is not None or settings.get("compact_runtime") == portable.KIND:
        checks["compact_device_profile"] = False
    return {"qualified": all(checks.values()), "checks": checks, "dataset_revision": fixture_data["revision"],
            **({"dataset": INDEPENDENT_DATASET} if independent_source is not None else {}),
            **({"evaluation_plan_sha256": plan[0]} if plan is not None else {}),
            **({"checkpoints_sha256": checkpoints_sha256} if checkpoints_sha256 else {}),
            "conversations": {"observed": observed, "minimum": minimum_conversations},
            "compact_routes": {"observed": summary["kept_small"], "required": required_compact},
            **({"sov_requests": report["sov_requests"]} if "sov_requests" in report else {}),
            **({"compact_device": device_report} if device_report is not None else {}),
            "full_passes": {"router": summary["router"], "sov": summary["sov"]},
            "rubric_items": {"router": summary["router_items"], "sov": summary["sov_items"]},
            "earlier_fixtures_sha256": earlier_sha256,
            "earlier_conversations": len(earlier_ids), "earlier_recording_hashes": len(earlier_recordings),
            "earlier_pcm_hashes": len(earlier_pcm_hashes), "earlier_user_dialogues": len(earlier_dialogues),
            "overlapping_conversation_ids": overlaps, "missing_frozen_exclusions": missing_exclusions,
            "reused_recording_hashes": reused_recordings, "reused_pcm_hashes": reused_pcm,
            "reused_user_dialogue_ids": reused_dialogues}


def require_offline_profile_fallback(endpoint):
    url = urlsplit(endpoint)
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        with socket.create_connection((url.hostname, port), timeout=1):
            raise ValueError("Stop the fallback server before starting a compact-only profile.")
    except ConnectionRefusedError:
        return


def profile(args):
    router = NativeRouterSnapshot(args.router_binary)
    fixture_path = args.directory / "fixtures.json"
    fixture_data = fixture_path.read_bytes()
    cases = {fixture["id"]: fixture for fixture in json.loads(fixture_data)["cases"]}
    missing = set(args.profile_id) - cases.keys()
    if missing:
        raise ValueError(f"Unknown profile fixtures: {', '.join(sorted(missing))}")
    fixtures = [cases[identity] for identity in args.profile_id]
    verify_recordings(args.directory, fixtures)
    compact_only = getattr(args, "profile_compact_only", False)
    endpoint_models = [("compact", args.small_endpoint, args.small_model)]
    if not compact_only:
        endpoint_models.append(("sov", args.sov_endpoint, args.sov_model))
    checkpoints = {}

    def verify_checkpoint(identity, root, runtime):
        observed = {"runtime": runtime, "files": checkpoint_files(identity, root)}
        if checkpoints.setdefault(identity, observed) != observed:
            raise ValueError(f"The checkpoint changed during profiling for {identity}.")

    def observe_servers(after_route=False):
        servers = {}
        if compact_only:
            require_offline_profile_fallback(args.sov_endpoint)
        for role, endpoint, model in endpoint_models:
            status = runtime_json(endpoint, "/runtime/status", args.timeout)
            pid, started_at = runtime_process(status)
            root, runtime = chat_checkpoint(status, model)
            if compact_only:
                runtime.update(chat_token_limits(endpoint, model, args.timeout))
                verify_checkpoint(model, root, runtime)
                asr = next((entry for entry in status["sidecars"]["residents"]
                            if entry["kind"] == "transcription" and entry.get("modelPath")), None)
                if asr is not None:
                    if asr.get("modelID") != args.asr_model:
                        raise ValueError(f"The compact server did not use {args.asr_model}.")
                    verify_checkpoint(args.asr_model, Path(asr["modelPath"]), {"variant": asr.get("variant")})
                    if after_route and args.release_transcription and (
                        asr.get("loaded") is not False or asr.get("lastEvictionReason") != "request_completed"
                    ):
                        raise ValueError("The compact server did not release Parakeet after transcription.")
                elif after_route:
                    raise ValueError(f"The compact server did not report the checkpoint for {args.asr_model}.")
            servers[role] = {"pid": pid, "started_at": started_at, "endpoint": endpoint,
                             "model": model, "runtime": runtime}
        return servers

    server_processes = observe_servers()
    pids = [server["pid"] for server in server_processes.values()]
    if len(set(pids)) != len(pids):
        raise ValueError("Profiling requires separate server processes for the compact and SOV paths.")
    if args.profile_pids is not None and list(args.profile_pids) != pids:
        raise ValueError(f"The supplied profile PIDs do not match the profiled endpoints ({', '.join(map(str, pids))}).")

    def verify_servers(after_route=False):
        if observe_servers(after_route) != server_processes:
            raise ValueError("A model server process or runtime settings changed during profiling. Start a fresh profile.")

    def routed(fixture):
        router.verify()
        started = time.perf_counter()
        try:
            reply = api.native_voice_route(args, fixture["id"], recorded_turns(args.directory, fixture),
                                          profile_memory=compact_only)
        except RuntimeError as error:
            if compact_only:
                raise ValueError(str(error)) from error
            raise
        elapsed = time.perf_counter() - started
        router.verify()
        if compact_only and reply["route"] != "small":
            raise ValueError(f"The conversation {fixture['id']} required the fallback path.")
        measurements = {"end_to_end_seconds": elapsed, "route": reply["route"],
                        "reason": reply["reason"], "native_seconds": reply["total_seconds"],
                        "transcription_seconds": reply["transcription_seconds"], "detection_seconds": reply["detection_seconds"],
                        "reply_seconds": reply["reply"]["seconds"]}
        if compact_only:
            measurements.update(compact_reply_signature(reply["transcripts"], reply["reply"]))
            measurements[api.ROUTER_CLIENT_PEAK] = reply[api.ROUTER_CLIENT_PEAK]
        return measurements

    def direct(fixture):
        started = time.perf_counter()
        direct_sov(args, fixture)
        return {"end_to_end_seconds": time.perf_counter() - started}

    def memory(binary, after_route=False):
        verify_servers(after_route)
        output = subprocess.check_output([binary, *map(str, pids)], text=True)
        samples = list(map(json.loads, output.splitlines()))
        by_pid = {sample["pid"]: sample for sample in samples}
        if len(samples) != len(pids) or by_pid.keys() != set(pids):
            raise ValueError("The process memory sample does not match the profiled servers.")
        verify_servers(after_route)
        return {role: by_pid[server["pid"]] for role, server in server_processes.items()}

    rows = []
    measures = (routed,) if compact_only else (routed, direct)
    host_memory = {}
    with TemporaryDirectory(prefix="mere-voice-profile-") as temp:
        sampler = Path(temp) / "process-memory"
        source = Path(__file__).with_name("voice-route-process-memory.c")
        subprocess.run(["xcrun", "clang", "-O2", "-o", sampler, source], check=True)
        before = memory(sampler)
        if compact_only:
            host_memory["vm_stat_before_warmup"] = subprocess.check_output(["vm_stat"], text=True)
        warmup = {measure.__name__: measure(fixtures[0]) for measure in measures}
        verify_servers(after_route=True)
        for iteration in range(args.profile_repeats):
            for fixture in fixtures:
                order = measures if iteration % 2 == 0 else reversed(measures)
                measurements = {measure.__name__: measure(fixture) for measure in order}
                row = {"id": fixture["id"], "iteration": iteration + 1, **measurements}
                if compact_only:
                    row["memory_after"] = memory(sampler, after_route=True)["compact"]
                else:
                    verify_servers()
                rows.append(row)
                print(f"{fixture['id']} repetition {iteration + 1}/{args.profile_repeats}", flush=True)
        after = memory(sampler)
        if compact_only:
            host_memory["vm_stat_after"] = subprocess.check_output(["vm_stat"], text=True)
            host_memory["hardware_model"] = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()

    medians = {}
    for fixture in fixtures:
        repetitions = [row for row in rows if row["id"] == fixture["id"]]
        medians[fixture["id"]] = {
            measure.__name__: statistics.median(row[measure.__name__]["end_to_end_seconds"] for row in repetitions)
            for measure in measures
        }
    api.verify_native_router(router.binary, router.fingerprint)
    report = {
        **router.fingerprint,
        "fixtures_sha256": hashlib.sha256(fixture_data).hexdigest(),
        "warmup_id": fixtures[0]["id"], "max_tokens": args.max_tokens,
        "release_transcription": args.release_transcription,
        "verify_bystanders": getattr(args, "verify_bystanders", False),
        "machine_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
        "server_processes": server_processes,
        "memory_before_warmup": before, "memory_after": after, "medians": medians, "runs": rows,
    }
    if compact_only:
        if fixture_path.read_bytes() != fixture_data:
            raise ValueError("The prepared fixtures changed during profiling.")
        verify_recordings(args.directory, fixtures)
        report["checkpoints"] = {
            identity: {"runtime": checkpoint["runtime"], "files": hash_checkpoint_files(checkpoint["files"])}
            for identity, checkpoint in checkpoints.items()
        }
        report["host_memory"] = host_memory
        report["warmup_route"] = warmup["routed"]
        verify_servers(after_route=True)
    write_json(args.directory / ("profile-compact.json" if compact_only else "profile.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "freeze", "run", "score", "route", "profile", "qualify", "archive"])
    parser.add_argument("directory", type=Path,
                        help="Evaluation directory, conversation JSON for route, or output manifest for archive")
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--per-axis", type=int, default=4)
    sample.add_argument("--all-remaining", action="store_const", const=None, dest="per_axis",
                        help="Prepare all unexcluded conversations in the selected groups")
    parser.add_argument("--axis", action="append", choices=AXES,
                        help="Limit preparation to the specified groups, repeat for more groups")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--exclude-fixtures", type=Path, help="Earlier conversations to exclude or check for overlap")
    parser.add_argument("--prior-run", action="append", type=Path, default=[],
                        help="Prepared evaluation directory to include in archive, repeat for each directory")
    parser.add_argument("--exclude-id", action="append", default=[],
                        help="Known incomplete conversation ID to exclude in archive, repeat for each ID")
    parser.add_argument("--minimum-conversations", type=int, help="Minimum cohort size to require for qualify")
    parser.add_argument("--compact-device-profile", type=Path,
                        help="Matching compact-only profile from an 8 GiB Mac, required for independent qualification")
    parser.add_argument("--checkpoint-reference", type=Path,
                        help="Pin the checkpoints and effective settings recorded in a previous native settings.json")
    parser.add_argument("--sequential", action="store_true", help="Freeze a plan for the one-server-at-a-time workflow")
    parser.add_argument("--evaluation-plan-sha256",
                        help="Checksum recorded before running the independent evaluation")
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument("--dataset-revision", type=dataset_revision, default=REVISION,
                         help="Pinned revision of ScaleAI/audiomc for prepare and qualify")
    dataset.add_argument("--independent-manifest", type=Path,
                         help="Pinned local human-recorded manifest for prepare and qualify")
    parser.add_argument("--policy", choices=["agreement", "corrections"], default="agreement")
    parser.add_argument("--router-binary", type=lambda path: Path(path).resolve(),
                        help="Evaluate the native speech route command using this mere.run binary")
    parser.add_argument("--release-transcription", action="store_true",
                        help="Request Parakeet release after the final turn in native run, route, or profile")
    parser.add_argument("--verify-bystanders", action="store_true",
                        help="Check the final recording for bystander speech in native run, route, or profile")
    parser.add_argument("--small-endpoint", default="http://127.0.0.1:18970")
    parser.add_argument("--sov-endpoint", default="http://127.0.0.1:18971")
    parser.add_argument("--small-model", default=COMPACT_MODEL)
    parser.add_argument("--asr-model", default=ASR_MODEL)
    parser.add_argument("--sov-model", default=SOV_MODEL)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--profile-id", action="append", default=[], help="Conversation ID to profile, repeat for more cases")
    parser.add_argument("--profile-compact-only", action="store_true", help="Profile compact routes with SOV offline")
    parser.add_argument("--profile-pids", type=int, nargs="+", metavar="PID",
                        help="Check the compact PID and, in a two-server profile, the SOV PID")
    parser.add_argument("--profile-repeats", type=int, default=2)
    args = parser.parse_args()
    for flag, enabled in [("--release-transcription", args.release_transcription),
                          ("--verify-bystanders", args.verify_bystanders)]:
        if enabled and (args.router_binary is None or args.stage not in {"freeze", "run", "route", "profile"}):
            parser.error(f"{flag} requires --router-binary and a freeze, run, route, or profile stage.")
    if args.independent_manifest is not None and args.stage not in {"prepare", "qualify"}:
        parser.error("--independent-manifest applies to prepare and qualify.")
    if args.compact_device_profile is not None and args.stage != "qualify":
        parser.error("--compact-device-profile applies to qualify.")
    if (args.sequential or args.checkpoint_reference is not None) and args.stage != "freeze":
        parser.error("--sequential and --checkpoint-reference apply to freeze.")
    if args.evaluation_plan_sha256 is not None and (
        args.stage != "qualify" or args.independent_manifest is None
        or not re.fullmatch(r"[0-9a-f]{64}", args.evaluation_plan_sha256)
    ):
        parser.error("--evaluation-plan-sha256 needs the recorded SHA-256 and --independent-manifest for qualify.")
    if args.stage == "archive":
        if not args.prior_run:
            parser.error("Archive needs at least one --prior-run.")
        if args.directory.resolve() in {(directory / "fixtures.json").resolve() for directory in args.prior_run}:
            parser.error("Write the archive to a separate exclusion manifest.")
        try:
            write_json(args.directory, archive_exclusions(args.prior_run, args.exclude_id))
        except (OSError, ValueError, KeyError, wave.Error, EOFError) as error:
            parser.error(str(error))
        return 0
    if args.stage == "qualify":
        if (args.router_binary is None or args.exclude_fixtures is None
                or args.minimum_conversations is None or args.minimum_conversations < 1):
            parser.error("Qualify needs --router-binary, --exclude-fixtures, and a positive --minimum-conversations.")
        try:
            result = qualify(args.directory, args.router_binary, args.exclude_fixtures, args.minimum_conversations,
                             revision=args.dataset_revision, independent_source=args.independent_manifest,
                             compact_device_profile=args.compact_device_profile,
                             evaluation_plan_sha256=args.evaluation_plan_sha256)
        except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return 0 if result["qualified"] else 1
    if args.router_binary is not None and args.policy != "corrections":
        parser.error("--router-binary requires --policy corrections.")
    if args.router_binary is not None and any(
        getattr(args, name) != parser.get_default(name) for name in ("small_model", "asr_model", "sov_model")
    ):
        parser.error("Native routing uses the default compact, transcription, and SOV model IDs.")
    if args.stage == "profile" and (args.router_binary is None or not args.profile_id or args.profile_repeats < 1):
        parser.error("Profile needs --router-binary, at least one --profile-id, and positive --profile-repeats.")
    if args.profile_compact_only and args.stage != "profile":
        parser.error("--profile-compact-only applies to profile.")
    if args.stage == "profile" and args.profile_pids is not None and len(args.profile_pids) != (1 if args.profile_compact_only else 2):
        parser.error("--profile-pids needs one PID for a compact-only profile or two for a two-server profile.")
    if args.stage == "profile" and args.profile_pids is not None and min(args.profile_pids) < 1:
        parser.error("--profile-pids must contain positive process IDs.")
    for endpoint in (args.small_endpoint, args.sov_endpoint):
        if urlsplit(endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
            parser.error("Use loopback endpoints for both audio models.")
    if args.stage == "freeze":
        if args.router_binary is None or args.checkpoint_reference is None or min(args.timeout, args.max_tokens) <= 0:
            parser.error("Freeze needs --router-binary, --checkpoint-reference, and positive timeout and token settings.")
        try:
            print(freeze_evaluation(args))
        except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as error:
            parser.error(str(error))
    elif args.stage == "prepare":
        if args.independent_manifest is not None:
            if args.exclude_fixtures is None:
                parser.error("Independent preparation needs --exclude-fixtures.")
            try:
                prepare_independent(args.directory, args.independent_manifest, args.exclude_fixtures)
            except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as error:
                parser.error(str(error))
        else:
            axes = tuple(axis for axis in AXES if not args.axis or axis in args.axis)
            prepare(args.directory, args.per_axis, args.seed, axes=axes, revision=args.dataset_revision,
                    exclude_fixtures=args.exclude_fixtures)
    elif args.stage == "run":
        benchmark(args)
    elif args.stage == "route":
        live_route(args)
    elif args.stage == "profile":
        try:
            profile(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        try:
            score(args.directory)
        except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
