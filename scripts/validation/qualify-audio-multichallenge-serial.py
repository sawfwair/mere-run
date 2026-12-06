"""Run native Audio MultiChallenge qualification with one model server at a time."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
import fcntl
import hashlib
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlsplit

import portable_voice_qualification as portable


def freeze_hash(data):
    return hashlib.sha256(data).hexdigest()


def path_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_harness(path):
    root = path.resolve(strict=True).parent
    sys.path.insert(0, str(root))
    try:
        spec = spec_from_file_location("audiomc_qualification", path)
        evaluator = module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        return evaluator
    finally:
        sys.path.remove(str(root))


def loopback(endpoint):
    address = urlsplit(endpoint)
    if (address.scheme != "http" or address.hostname not in {"localhost", "127.0.0.1", "::1"}
            or address.username is not None or address.password is not None or address.path not in {"", "/"}
            or address.query or address.fragment):
        raise ValueError(f"Expected a loopback HTTP origin: {endpoint}")
    return endpoint.rstrip("/")


def request_hash(path, mime, body):
    if path == "/v1/chat/completions":
        return freeze_hash(encode([path, json.loads(body)]))
    if path != "/v1/audio/transcriptions":
        raise ValueError(f"Unexpected inference path: {path}")
    form = BytesParser(policy=policy.default).parsebytes(f"Content-Type: {mime}\r\n\r\n".encode() + body)
    if not form.is_multipart():
        raise ValueError("Expected a multipart transcription request.")
    fields = [(part.get_param("name", header="content-disposition"), part.get_filename() or "",
               part.get_content_type(), freeze_hash(part.get_payload(decode=True))) for part in form.iter_parts()]
    if not fields or any(not key for key, *_ in fields) or len({key for key, *_ in fields}) != len(fields):
        raise ValueError("Invalid or repeated transcription form field.")
    return freeze_hash(encode([path, sorted(fields)]))


@contextmanager
def endpoint(handler, errors):
    configured_key = os.environ.get("MERERUN_API_KEY")
    expected = f"Bearer {configured_key}".encode() if configured_key else None

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            supplied = self.headers.get("Authorization", "").encode()
            if expected is not None and not compare_digest(supplied, expected):
                self.respond(401, encode({"error": {"message": "Invalid local API key.", "type": "authentication_error"}}))
                return
            try:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                status, response = handler(self.path, self.headers["Content-Type"], body)
            except Exception as error:
                errors.append(error)
                status, response = 502, encode({"error": {"message": "Local qualification relay rejected a request.",
                                                          "type": "invalid_request_error"}})
            self.respond(status, response)

        def respond(self, status, response):
            self.send_response(status)
            self.send_header("Content-Length", str(len(response)))
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as listener:
        worker = Thread(target=listener.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{listener.server_port}"
        finally:
            listener.shutdown()
            worker.join()


def forward(evaluator, origin, timeout, path, mime, body):
    try:
        with evaluator.api.open_inference(origin, path, timeout, data=body, headers={"Content-Type": mime}) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


class CompactRequests:
    def __init__(self, upstream, previous):
        self.upstream = upstream
        self.previous = previous
        self.received = []

    def handle(self, path, mime, body):
        signature = request_hash(path, mime, body)
        index = len(self.received)
        if self.previous is None:
            code, payload = self.upstream(path, mime, body)
            event = [signature, code, payload.decode("utf-8")]
        else:
            if index >= len(self.previous) or self.previous[index][0] != signature:
                raise ValueError(f"Compact request {index + 1} differs from the recorded sequence.")
            event = self.previous[index]
            _, code, payload = event
            payload = payload.encode()
        self.received.append(event)
        return code, payload

    def verify(self):
        if self.previous is not None and self.received != self.previous:
            raise ValueError("The native router did not use every captured compact request.")


def original_audio_history(evaluator, args, fixture, prompt):
    return evaluator.history(fixture, lambda _, turn: {
        "role": "user", "content": [{"type": "audio_url", "audio_url": {
            "url": (args.directory / "clips" / turn["audio"]).resolve().as_uri(),
        }}],
    }, prompt)


def unframed_sov_request_hash(evaluator, args, fixture):
    messages = original_audio_history(evaluator, args, fixture, evaluator.PRIMARY)
    return freeze_hash(encode({"model": args.sov_model, "messages": messages,
                               "temperature": 0, "max_tokens": args.max_tokens}))


def audit_original_history(evaluator, args, fixture, payload):
    request = json.loads(payload)
    if request["model"] != args.sov_model:
        raise ValueError("SOV request changed its model ID.")
    expected = original_audio_history(evaluator, args, fixture, "")
    prefix, *messages = request["messages"]
    if prefix["role"] != "system" or messages != expected[1:]:
        raise ValueError("SOV did not receive the original recordings and ordered assistant history.")
    return freeze_hash(encode(request))


def mock_sov():
    return 200, encode({"id": "serial-capture-only", "created": 0, "model": "capture-placeholder",
                        "object": "chat.completion", "choices": [{"index": 0, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Capture placeholder."}}]})


def stable(row):
    result = {key: row.get(key) for key in ("id", "axis", "route", "reason", "transcripts", "detector", "bystander_cut")}
    keys = ("primary", "router") if row["route"] == "small" else ("primary",)
    for key in keys:
        result[key] = {field: value for field, value in row[key].items() if field != "seconds"}
    return result


def comparable_sov_requests(first, second, expected_count, unframed):
    # Direct SOV and the first fallback can arrive in either order. A real failed
    # framed reply can add the one documented unframed fallback request.
    if len(second) != expected_count or unframed not in first:
        return False
    remaining = list(second)
    for request in first:
        if request not in remaining:
            return False
        remaining.remove(request)
    return not remaining or (len(first) == 2 and first.count(unframed) == 1 and remaining == [unframed])


@dataclass(frozen=True)
class CasePhase:
    response: dict
    compact_requests: list
    sov_requests: list


def evaluate(evaluator, args, fixture, previous=None):
    errors = []
    compact = CompactRequests(lambda path, mime, body: forward(
        evaluator, args.small_endpoint, args.timeout, path, mime, body),
        previous["compact_requests"] if previous is not None else None)
    sov_requests = []
    unframed = unframed_sov_request_hash(evaluator, args, fixture)

    def sov(path, mime, body):
        if path != "/v1/chat/completions":
            raise ValueError("SOV qualification expects only chat requests.")
        signature = audit_original_history(evaluator, args, fixture, body)
        if previous is not None and signature not in previous["sov_requests"]:
            raise ValueError("The replay introduced a different SOV request.")
        sov_requests.append(signature)
        if previous is None:
            return mock_sov()
        return forward(evaluator, args.sov_endpoint, args.timeout, path, mime, body)

    with endpoint(compact.handle, errors) as compact_proxy, endpoint(sov, errors) as sov_proxy:
        proxied = SimpleNamespace(**(vars(args) | {"small_endpoint": compact_proxy, "sov_endpoint": sov_proxy}))
        with ThreadPoolExecutor(max_workers=1) as worker:
            result = evaluator.evaluate_native(proxied, fixture, worker)
    if errors:
        raise ValueError(str(errors[0])) from errors[0]
    compact.verify()
    expected = 1 + result["fallback_requests"]
    if previous is None:
        if len(sov_requests) != expected or unframed not in sov_requests:
            raise ValueError("Capture did not see the expected SOV requests.")
    else:
        if stable(result) != previous["expected"]:
            raise ValueError("Native routing or the compact reply changed during replay.")
        if not comparable_sov_requests(previous["sov_requests"], sov_requests, expected, unframed):
            raise ValueError("SOV replay must preserve the captured requests and retry only without correction framing.")
    return CasePhase(result, compact.received, sorted(sov_requests))


def write_once(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Saved qualification evidence differs: {path.name}")
        return
    write(path, encode(value))


def row_path(path, index):
    return path / f"{index:06}.json"


def collect_rows(path, cases):
    names = [row_path(path, i) for i, _ in enumerate(cases, 1)]
    if set(names) != set(path.glob("*.json")):
        raise ValueError(f"Expected every frozen conversation in {path.name}.")
    rows = [read(name) for name in names]
    if [row["id"] for row in rows] != [case["id"] for case in cases]:
        raise ValueError(f"Saved conversation order differs in {path.name}.")
    return rows, [path_hash(name) for name in names]


def capture(evaluator, args, cases, settings, checkpoints, router, evidence, *, portable_compact=None):
    baseline = evidence / "compact.json"
    write_once(baseline, {"settings": settings, "checkpoints": checkpoints.manifest})
    captures = evidence / "compact"
    captures.mkdir(exist_ok=True)
    capture_complete = evidence / "compact-receipt.json"
    if capture_complete.exists():
        _, pins = collect_rows(captures, cases)
        if read(capture_complete) != {"settings_sha256": path_hash(baseline), "captures_sha256": pins}:
            raise ValueError("A sealed compact capture was altered.")
        return
    for index, fixture in enumerate(cases, 1):
        path = row_path(captures, index)
        if path.exists():
            if read(path)["id"] != fixture["id"]:
                raise ValueError("A saved compact result names a different conversation.")
            continue
        router.verify()
        evaluator.verify_recordings(args.directory, [fixture])
        stages = None
        if portable_compact is None:
            row = evaluate(evaluator, args, fixture)
        else:
            with portable_compact.endpoint(args.directory, fixture) as (origin, stages):
                row = evaluate(evaluator, SimpleNamespace(**(vars(args) | {"small_endpoint": origin})), fixture)
            portable.verify_stages(fixture, stages, row.response["transcripts"])
        evaluator.verify_recordings(args.directory, [fixture])
        checkpoints.verify()
        router.verify()
        timing = {name: row.response[name] for name in ("transcription_seconds", "detection_seconds", "total_seconds")}
        timing["primary_seconds"] = row.response["primary"]["seconds"]
        if row.response["route"] == "small":
            timing["router_seconds"] = row.response["router"]["seconds"]
        write(path, encode({"id": fixture["id"], "expected": stable(row.response), "compact_timing": timing,
                            "compact_requests": row.compact_requests, "sov_requests": row.sov_requests,
                            **({"portable_operations": stages} if stages is not None else {})}))
        print(f"compact {index}/{len(cases)} {fixture['id']}", flush=True)
    _, pins = collect_rows(captures, cases)
    write_once(capture_complete, {"settings_sha256": path_hash(baseline), "captures_sha256": pins})


def replay(evaluator, args, cases, settings, checkpoints, router, evidence):
    compact = evidence / "compact.json"
    capture_seal = evidence / "compact-receipt.json"
    saved = read(compact)
    recorded, pins = collect_rows(evidence / "compact", cases)
    if (saved["settings"] != settings
            or read(capture_seal) != {"settings_sha256": path_hash(compact), "captures_sha256": pins}):
        raise ValueError("The compact capture and SOV replay must use the same frozen inputs and harness.")
    settings = settings | {"checkpoints": saved["checkpoints"] | checkpoints.manifest}
    plan = evaluator.evaluation_plan(args.directory, settings)
    combined = evidence / "final-settings.json"
    write_once(combined, settings)
    checkpoint_digest = evaluator.checkpoint_digest(settings["checkpoints"])
    replies = evidence / "replay"
    replies.mkdir(exist_ok=True)
    for index, (fixture, previous) in enumerate(zip(cases, recorded, strict=True), 1):
        path = row_path(replies, index)
        if path.exists():
            if read(path)["capture_sha256"] != pins[index - 1]:
                raise ValueError("A saved SOV result does not match the compact capture.")
            continue
        router.verify()
        evaluator.verify_recordings(args.directory, [fixture])
        row = evaluate(evaluator, args, fixture, previous)
        evaluator.verify_recordings(args.directory, [fixture])
        checkpoints.verify()
        router.verify()
        timing = previous["compact_timing"]
        result = row.response | {name: timing[name] for name in ("transcription_seconds", "detection_seconds", "total_seconds")}
        result["checkpoints_sha256"] = checkpoint_digest
        result["primary"]["seconds"] = timing["primary_seconds"]
        if result["route"] == "small":
            result["router"]["seconds"] = timing["router_seconds"]
        else:
            # A phased replay cannot measure native end-to-end escalation time.
            result["total_seconds"] = None
        write(path, encode({"id": fixture["id"], "capture_sha256": pins[index - 1],
                            "result": result, "sov_requests": row.sov_requests}))
        print(f"sov {index}/{len(cases)} {fixture['id']} {result['route']}", flush=True)
    stored, replay_hashes = collect_rows(replies, cases)
    result = [line["result"] for line in stored]
    evaluator.verify_checkpoint_rows(settings, result)
    labels = {row["id"]: evaluator.grading_labels(row, plan[1] if plan is not None else None) for row in result}
    packet = [evaluator.grading_entry(fixture, row, labels[row["id"]]) for fixture, row in zip(cases, result, strict=True)]
    args_directory = args.directory
    for name, data in {
        "generations.jsonl": b"".join(encode(row) for row in result),
        "grading-packet.json": encode(packet), "grading-key.json": encode(labels), "settings.json": encode(settings),
    }.items():
        output = args_directory / name
        if output.exists() and output.read_bytes() != data:
            raise ValueError(f"A prior result already occupies {output}.")
        write(output, data)
    write_once(evidence / "replay-receipt.json", {"capture_sha256": path_hash(capture_seal),
                                                 "replays_sha256": replay_hashes, "settings_sha256": path_hash(combined)})
    evaluator.verify_sequential_evidence(args_directory, settings, result)


def profile(evaluator, args, settings, router, cases, reference_path, evidence):
    evaluator.require_offline_profile_fallback(args.sov_endpoint)
    reference_data = reference_path.read_bytes()
    reference = json.loads(reference_data)
    portable.reference_settings(settings, reference_data, reference)
    directory = args.directory
    saved = read(directory / "settings.json")
    if settings != {key: value for key, value in saved.items() if key not in {"checkpoints", "evaluation_plan_sha256"}}:
        raise ValueError("The portable hardware profile must match the frozen quality run settings.")
    evaluator.evaluation_plan(directory, saved, require_started=True)
    rows = [json.loads(line) for line in (directory / "generations.jsonl").read_bytes().splitlines()]
    if [row["id"] for row in rows] != [case["id"] for case in cases]:
        raise ValueError("Portable hardware profiling needs every frozen quality conversation.")
    evaluator.verify_checkpoint_rows(saved, rows)
    evaluator.verify_sequential_evidence(directory, saved, rows)
    compact = portable.PortableCompact(evaluator, args, reference)
    with (evidence / "phase.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = directory / "profile-portable.json"
        if output.exists():
            raise ValueError("A sealed portable device profile already exists.")
        result = portable.profile(directory, args, saved, compact, router, cases, rows)
        evaluator.require_offline_profile_fallback(args.sov_endpoint)
        write_once(output, result)


def execute(evaluator, args):
    args.directory = args.directory.resolve(strict=True)
    args.router_binary = args.router_binary.resolve(strict=True)
    args.small_endpoint = loopback(args.small_endpoint)
    args.sov_endpoint = loopback(args.sov_endpoint)
    if args.small_endpoint == args.sov_endpoint or min(args.timeout, args.max_tokens) <= 0:
        raise ValueError("Use distinct model endpoints and positive timeout and token settings.")

    reference_path = getattr(args, "portable_reference", None)
    uses_kit = getattr(args, "portable_kit", None) is not None
    is_reference = args.phase == "reference"
    is_profile = args.phase == "profile"
    if uses_kit != (is_reference or is_profile or (reference_path is not None and args.phase == "capture")):
        raise ValueError("Portable reference, capture, and profile need the device kit and both compact model paths.")
    if (is_reference or is_profile) and reference_path is None:
        raise ValueError("Provide --portable-reference.")

    fixture_path = args.directory / "fixtures.json"
    manifest = fixture_path.read_bytes()
    cases = json.loads(manifest)["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected a nonempty set of uniquely identified prepared conversations.")
    evaluator.verify_recordings(args.directory, cases, compare_pcm=True)
    args.policy = "corrections"
    args.small_model, args.asr_model, args.sov_model = evaluator.COMPACT_MODEL, evaluator.ASR_MODEL, evaluator.SOV_MODEL
    settings, router = evaluator.benchmark_settings(args, fixture_path)
    if settings["fixtures_sha256"] != freeze_hash(manifest) or "native_policy_sha256" not in settings:
        raise ValueError("Sequential qualification needs a frozen manifest and bundled native policy.")
    evaluator.use_sequential_evaluation(settings, Path(__file__))
    warmup = args.directory / "clips" / cases[0]["turns"][0]["audio"]

    if is_reference:
        portable.check_options(settings)
        evaluator.require_offline_profile_fallback(args.small_endpoint)
        compact = portable.PortableCompact(evaluator, args)
        sov = evaluator.NativeCheckpoints(args, warmup, include_compact=False)
        reference = {"compact_runtime": portable.KIND, "adapter": compact.adapter,
                     "checkpoints": compact.manifest | sov.manifest}
        evaluator.verify_checkpoint_rows(settings | {"compact_runtime": portable.KIND,
                                                     "checkpoints": reference["checkpoints"]}, [])
        router.verify()
        compact.verify()
        sov.verify()
        with reference_path.open("xb") as output:
            output.write(encode(reference))
        print(path_hash(reference_path))
        return

    evidence = args.directory / "serial-evidence"
    if is_profile:
        profile(evaluator, args, settings, router, cases, reference_path, evidence)
        return
    evidence.mkdir(exist_ok=True)
    with (evidence / "phase.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        role = "compact" if args.phase == "capture" else "sov"
        offline = args.sov_endpoint if role == "compact" else args.small_endpoint
        evaluator.require_offline_profile_fallback(offline)
        reference = None
        if reference_path is not None:
            reference_data = reference_path.read_bytes()
            reference = json.loads(reference_data)
            portable.reference_settings(settings, reference_data, reference)
            if role == "compact":
                evaluator.require_offline_profile_fallback(args.small_endpoint)
        plan = evaluator.evaluation_plan(args.directory, settings)
        if plan is not None:
            settings["evaluation_plan_sha256"] = plan[0]
        portable_compact = None
        if reference is not None and role == "compact":
            checkpoints = portable_compact = portable.PortableCompact(evaluator, args, reference)
        else:
            checkpoints = evaluator.NativeCheckpoints(args, warmup, include_compact=role == "compact", include_sov=role == "sov")
        if reference is not None and any(reference["checkpoints"].get(key) != value for key, value in checkpoints.manifest.items()):
            raise ValueError("The observed checkpoints differ from the portable reference.")
        if plan is not None:
            evaluator.evaluation_plan(args.directory, settings | {"checkpoints": checkpoints.manifest})
        if role == "compact":
            capture(evaluator, args, cases, settings, checkpoints, router, evidence, portable_compact=portable_compact)
        else:
            replay(evaluator, args, cases, settings, checkpoints, router, evidence)
        evaluator.require_offline_profile_fallback(offline)
        router.verify()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reference", "capture", "replay", "profile"))
    parser.add_argument("directory", type=Path, help="Prepared benchmark directory")
    parser.add_argument("--router-binary", required=True, type=Path)
    parser.add_argument("--small-endpoint", default="http://127.0.0.1:18970")
    parser.add_argument("--sov-endpoint", default="http://127.0.0.1:18971")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--release-transcription", action="store_true")
    parser.add_argument("--verify-bystanders", action="store_true")
    parser.add_argument("--portable-reference", type=Path, help="Write or use the frozen portable checkpoint reference")
    parser.add_argument("--portable-kit", type=Path, help="Extracted and trusted compact voice device kit")
    parser.add_argument("--portable-gguf", type=Path, help="Pinned Gemma GGUF checkpoint")
    parser.add_argument("--portable-parakeet", type=Path, help="Pinned Parakeet checkpoint directory")
    parser.add_argument("--portable-prefix", type=Path, default=Path("/opt/homebrew"))
    parser.add_argument("--profile-id", action="append", default=[], help="Compact quality-run case to profile")
    args = parser.parse_args()
    if args.profile_id and args.phase != "profile":
        parser.error("--profile-id applies to profile.")
    local_assets = (args.portable_kit, args.portable_gguf, args.portable_parakeet)
    if any(local_assets) and not all(local_assets):
        parser.error("Specify --portable-kit, --portable-gguf, and --portable-parakeet together.")
    try:
        execute(load_harness(Path(__file__).with_name("qualify-audio-multichallenge.py")), args)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
