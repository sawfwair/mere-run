"""Use the portable device kit as the compact arm of voice qualification."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
import os
from math import ceil, isfinite
from pathlib import Path
import struct
import subprocess
import sys
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

KIT_FILES = ("device-run.json", "run.py", "verify_runtime.py", "voice_upload.py", "process-memory.c")
KIND = "portable-gguf-v1"
MAX_TOKENS = 512
TIMEOUT = 165
LIFETIME = "lifetime_peak_physical_footprint_bytes"
PROFILE_KEYS = ("fixtures_sha256", "native_router_sha256", "native_policy_sha256",
                "portable_reference_sha256", "max_tokens", "request_timeout_seconds",
                "release_transcription", "verify_bystanders")


def check_options(settings):
    if (not settings["release_transcription"] or settings["verify_bystanders"]
            or settings["max_tokens"] != MAX_TOKENS or settings["request_timeout_seconds"] != TIMEOUT):
        raise ValueError("Portable inference needs released transcription, 512 tokens, a 165-second timeout, and bystander verification off.")


def reference_settings(settings, data, reference):
    check_options(settings)
    if reference.get("compact_runtime") != KIND:
        raise ValueError("Expected a portable checkpoint reference.")
    settings.update(compact_runtime=KIND, portable_reference_sha256=sha256(data).hexdigest())
    source = Path(__file__)
    settings["harness_sha256"][source.name] = sha256(source.read_bytes()).hexdigest()


def verify_checkpoint(checkpoint):
    runtime = checkpoint["runtime"]
    files = checkpoint["files"]
    if (files.keys() != {"weights.gguf"} or files["weights.gguf"]["bytes"] <= 0
            or runtime["format"] != "gguf" or runtime["residency"] != "cold_per_conversation"
            or runtime["kit"].keys() != set(KIT_FILES)
            or (not runtime["arguments"] or not all(isinstance(option, str) for option in runtime["arguments"]))
            or not runtime["linked_runtime"]["files"] or not runtime["router_bundle"]):
        raise ValueError("Invalid portable Gemma checkpoint or runtime manifest.")



def import_kit(kit):
    sys.path.insert(0, str(kit))
    try:
        spec = spec_from_file_location("mere_portable_device_kit", kit / "run.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(kit))
    for name in ("verify_runtime", "voice_upload"):
        if Path(sys.modules[name].__file__).resolve() != (kit / f"{name}.py").resolve():
            raise ValueError(f"Loaded {name} from outside of the selected device kit.")
    module.Case = portable_case(module)
    return module


def padded_wav(original, milliseconds):
    # The native empty-transcript retry appends PCM silence to this fixed WAV layout.
    mutable = bytearray(original)
    mutable.extend(bytes(milliseconds * 32))
    struct.pack_into("<I", mutable, 4, len(mutable) - 8)
    struct.pack_into("<I", mutable, 40, len(mutable) - 44)
    return bytes(mutable)


def portable_case(device):
    class PortableCase(device.Case):
        def transcribe_excerpt(self, request):
            # Only the final original recording can produce the native padded retry.
            original = self.operations[len(self.turns) - 1]
            if original["transcript_sha256"] != sha256(b"").hexdigest():
                return super().transcribe_excerpt(request)
            if any(event["stage"] == "asr_excerpt" and "padding_ms" not in event
                   for event in self.operations):
                return super().transcribe_excerpt(request)
            length = int(request.headers["Content-Length"])
            if not 0 < length <= 340_000:
                raise ValueError("Invalid portable ASR retry payload size.")
            data = request.rfile.read(length)
            boundary = request.headers.get_param("boundary")
            prefix, suffix = device.multipart_edges(boundary, True)
            final = self.args.clips / self.turns[-1]["clip"]
            if 16_044 <= final.stat().st_size <= 320_044 and data.startswith(prefix) and data.endswith(suffix):
                sound = data[len(prefix):-len(suffix)]
                past = [event["padding_ms"] for event in self.operations if "padding_ms" in event]
                if len(past) < 2:
                    milliseconds = (50, 100)[len(past)]
                    if sound == padded_wav(final.read_bytes(), milliseconds):
                        return self.padded_transcription(sound, milliseconds)
            request.rfile = BytesIO(data)
            return super().transcribe_excerpt(request)

        def padded_transcription(self, sound, milliseconds):
            started = monotonic()
            clip = self.directory / f"padded-{milliseconds}.wav"
            with clip.open("xb") as handle:
                handle.write(sound)
            spoken, peak = device.measured_child(
                [self.args.router, "speech", "transcribe", clip, "--backend", "parakeet", "--provider", "mlx",
                 "--model", self.args.parakeet, "--max-tokens", "448", "--no-timestamps", "--quiet"],
                self.env, 90)
            self.operations.append({"stage": "asr_excerpt", "padding_ms": milliseconds,
                                    "audio_sha256": sha256(sound).hexdigest(),
                                    "original_audio_sha256": self.turns[-1]["sha256"],
                                    "transcript_sha256": sha256(spoken.encode()).hexdigest(),
                                    "process_peak_bytes": peak, "seconds": monotonic() - started})
            return 200, "application/json", json.dumps({"text": spoken}).encode()

    return PortableCase


def fixture_turns(fixture):
    return [{"clip": turn["audio"], "sha256": turn["sha256"], "assistant_text": turn["assistant_text"]}
            for turn in fixture["turns"]]


class PortableCompact:
    def __init__(self, evaluator, args, reference=None):
        self.evaluator = evaluator
        kit = args.portable_kit.resolve(strict=True)
        self.kit = kit
        files = {name: evaluator.file_identity(kit / name) for name in KIT_FILES}
        adapter = evaluator.hash_checkpoint_files(files)
        if reference is not None and adapter != reference["adapter"]:
            raise ValueError("The portable device kit differs from its frozen reference.")
        self.device = import_kit(kit)
        receipt = kit / "device-run.json"
        self.config = json.loads(receipt.read_bytes())
        self.assets = SimpleNamespace(
            prefix=args.portable_prefix.resolve(strict=True), router=args.router_binary,
            gguf=args.portable_gguf.resolve(strict=True), parakeet=args.portable_parakeet.resolve(strict=True),
            clips=kit / "clips",
        )
        self.host = self.device.verify_runtime.verify(self.assets.prefix, receipt, self.assets)
        asr = {name: evaluator.file_identity(self.assets.parakeet / name) for name in self.config["parakeet"]}
        gguf = {"weights.gguf": evaluator.file_identity(self.assets.gguf)}
        linked = {name: evaluator.file_identity(self.assets.prefix / name) for name in self.config["runtime"]["files"]}
        self.files = {kit / name: item for name, item in files.items()} | {
            self.assets.parakeet / name: item for name, item in asr.items()
        } | {self.assets.gguf: gguf["weights.gguf"]} | {
            self.assets.prefix / name: item for name, item in linked.items()
        }
        # The portable profile ships the executable and its linked Swift and MLX assets together.
        self.router_root = self.assets.router.parent
        self.router_files = self.router_bundle_files()
        self.files.update({self.router_root / name: identity for name, identity in self.router_files.items()})
        router_bundle = evaluator.hash_checkpoint_files(self.router_files)
        env = self.config["environment"]
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("MERERUN_", "LLAMA_ARG_", "GGML_", "DYLD_", "MLX_"))} | env
        # The kit learns its paths from the verified files. Keep host-local paths outside the reference.
        self.manifest = {
            evaluator.COMPACT_MODEL: {
                "files": {"weights.gguf": self.config["gguf"]},
                "runtime": {"format": "gguf", "kit": adapter, "linked_runtime": self.config["runtime"],
                            "arguments": self.config["llama_fixed_options"],
                            "environment": env, "router_bundle": router_bundle, "residency": "cold_per_conversation"},
            },
            evaluator.ASR_MODEL: {
                "files": {name: {"sha256": self.config["parakeet"][name], "bytes": identity[3]}
                          for name, identity in asr.items()},
                "runtime": {"engine": "parakeet", "max_tokens": 448, "environment": env,
                            "residency": "separate_process_per_recording"},
            },
        }
        self.adapter = adapter
        if reference is not None and any(reference["checkpoints"].get(key) != value for key, value in self.manifest.items()):
            raise ValueError("The observed portable checkpoints differ from the frozen reference.")
        self.verify()

    def router_bundle_files(self):
        return {str(path.relative_to(self.router_root)): self.evaluator.file_identity(path)
                for path in sorted(self.router_root.rglob("*")) if path.is_file() and path.name != ".DS_Store"}

    def verify(self):
        if self.router_bundle_files() != self.router_files:
            raise ValueError("The portable router bundle changed during inference.")
        for path, observed in self.files.items():
            if self.evaluator.file_identity(path) != observed:
                raise ValueError(f"A portable checkpoint, runtime object, or kit file changed: {path.name}.")

    def compile_probe(self, path):
        subprocess.run(["/usr/bin/clang", "-O2", self.kit / "process-memory.c", "-o", path], check=True)

    @contextmanager
    def endpoint(self, directory, fixture):
        self.verify()
        assets = SimpleNamespace(**(vars(self.assets) | {"clips": (directory / "clips").resolve()}))
        with TemporaryDirectory() as temporary, ExitStack() as stack:
            folder = Path(temporary)
            probe = folder / "process-memory"
            self.compile_probe(probe)
            turns = fixture_turns(fixture)
            case = self.device.Case(assets, turns, self.config, probe, self.env, folder, stack)
            with self.device.serve(case) as origin:
                yield origin, case.operations
            if case.errors:
                raise ValueError(f"Portable inference failed for {fixture['id']}: {case.errors[0]}")
            verify_stages(fixture, case.operations)
        self.verify()


def verify_stages(fixture, rows, transcripts=None):
    count = len(fixture["turns"])
    originals = rows[:count]
    if (not count or [row["stage"] for row in originals] != ["asr"] * count
            or [row["audio_sha256"] for row in originals] != [turn["sha256"] for turn in fixture["turns"]]):
        raise ValueError("The portable ASR stage did not use every original recording in order.")
    remaining = rows[count:]
    first_chat = next((i for i, row in enumerate(remaining) if row["stage"] == "chat"), len(remaining))
    excerpts, chat = remaining[:first_chat], remaining[first_chat:]
    retries = [row for row in excerpts if "padding_ms" in row]
    if (any(row["stage"] != "asr_excerpt" for row in excerpts) or len(excerpts) - len(retries) > 2
            or not chat or any(row["stage"] != "chat" for row in chat)):
        raise ValueError("The portable run overlapped ASR and decoder work or lacked a decoder request.")
    if retries and (
        [event["padding_ms"] for event in retries] not in ([50], [50, 100])
        or retries != excerpts[:len(retries)]
        or originals[-1]["transcript_sha256"] != sha256(b"").hexdigest()
        or any(event["original_audio_sha256"] != originals[-1]["audio_sha256"] for event in retries)
    ):
        raise ValueError("The portable run did not anchor its padded ASR retries to the original final recording.")
    if transcripts is not None:
        original_digests = [row["transcript_sha256"] for row in originals]
        actual = [sha256(text.encode()).hexdigest() for text in transcripts]
        allowed = [original_digests]
        if len(retries) == 2:
            allowed.append(original_digests[:-1] + [retries[-1]["transcript_sha256"]])
        if actual not in allowed:
            raise ValueError("The portable ASR responses do not match the routed transcripts.")


def signature(row):
    return {"route": row["route"], "reason": row["reason"], "finish": row["router"]["finish_reason"],
            "answer_sha256": sha256(row["router"]["answer"].encode()).hexdigest(),
            "transcript_sha256": [sha256(text.encode()).hexdigest() for text in row["transcripts"]]}


def read(path):
    return json.loads(path.read_bytes())


def profile(directory, args, settings, compact, router, fixtures, generations):
    if not args.profile_id or len(set(args.profile_id)) != len(args.profile_id):
        raise ValueError("Select distinct compact conversations with --profile-id.")
    selected = {case["id"]: case for case in fixtures if case["id"] in args.profile_id}
    routed = {row["id"]: row for row in generations if row["route"] == "small"}
    if set(args.profile_id) != selected.keys() or selected.keys() - routed.keys():
        raise ValueError("Every portable profile conversation must have a compact route in the frozen run.")
    config = dict(compact.config, cases={identity: fixture_turns(selected[identity]) for identity in args.profile_id})
    assets = SimpleNamespace(**(vars(compact.assets) | {"clips": (directory / "clips").resolve()}))
    rows = []
    with TemporaryDirectory(dir=directory, prefix="portable-device-") as temporary:
        profiles = Path(temporary)
        probe = profiles / "process-memory"
        compact.compile_probe(probe)
        for index, identity in enumerate(args.profile_id, 1):
            router.verify()
            compact.evaluator.verify_recordings(directory, [selected[identity]])
            path = profiles / str(index)
            measured = compact.device.benchmark_case(assets, identity, config, probe, compact.env, path)
            stages = read(path / "stages.json")
            live = read(path / "route.json")
            measured["signature"] = signature({**live, "router": live["reply"]})
            if stages["errors"] or measured["signature"] != signature(routed[identity]):
                raise ValueError(f"Portable device output differs from the quality run for {identity}.")
            rows.append({"measurement": measured, "stages": stages["operations"],
                         "decoder_samples": read(path / "gemma-memory.json")})
            compact.evaluator.verify_recordings(directory, [selected[identity]])
            compact.verify()
            router.verify()
            print(f"portable device {identity} {measured['end_to_end_seconds']:.2f}s", flush=True)
    evidence = {"kind": KIND, "checks": {field: settings[field] for field in PROFILE_KEYS},
                "checkpoints": compact.manifest, "host": compact.host, "workload": args.profile_id, "runs": rows}
    verify_profile(evidence, settings, fixtures, generations)
    return evidence


def memory_number(value):
    return type(value) is int and value > 0


def verify_profile(evidence, settings, fixtures, generations):
    if settings.get("compact_runtime") != KIND or evidence.get("kind") != KIND:
        raise ValueError("Use matching portable quality and hardware runs.")
    compact_keys = (settings["small_model"], settings["asr_model"])
    expected = {key: settings["checkpoints"][key] for key in compact_keys}
    if (evidence["checks"] != {field: settings[field] for field in PROFILE_KEYS}
            or evidence["checkpoints"] != expected):
        raise ValueError("The portable device profile and frozen quality run use different settings or checkpoints.")
    refs = {row["id"]: row for row in generations if row["route"] == "small"}
    cases = {case["id"]: case for case in fixtures}
    runs = evidence["runs"]
    order = [row["measurement"]["id"] for row in runs]
    if not order or len(set(order)) != len(order) or order != evidence["workload"]:
        raise ValueError("The portable device profile needs every declared workload case in order.")
    latencies, path_peaks, serving_peaks = [], [], []
    for row in runs:
        measured = row["measurement"]
        identity = measured["id"]
        if identity not in refs or identity not in cases or measured["signature"] != signature(refs[identity]):
            raise ValueError(f"The portable device reply differs from the frozen compact route for {identity}.")
        stages = row["stages"]
        verify_stages(cases[identity], stages, refs[identity]["transcripts"])
        asr = [stage["process_peak_bytes"] for stage in stages if stage["stage"] in {"asr", "asr_excerpt"}]
        chat = [stage for stage in stages if stage["stage"] == "chat"]
        samples = row["decoder_samples"]
        if len(samples) < 2 or not memory_number(samples[0]["pid"]):
            raise ValueError(f"Missing portable decoder memory samples for {identity}.")
        pid = samples[0]["pid"]
        charged = [sample[LIFETIME] for sample in samples]
        all_samples = samples + chat
        if (any(sample["pid"] != pid or not memory_number(sample[LIFETIME]) for sample in all_samples)
                or charged != sorted(charged) or any(stage["status"] != 200 for stage in chat)):
            raise ValueError(f"Invalid portable decoder lifetime samples for {identity}.")
        overhead = [measured["router_peak_bytes"], measured["relay_peak_bytes"]]
        if not all(map(memory_number, asr + overhead)):
            raise ValueError(f"Missing portable process memory measurements for {identity}.")
        decoder = max(sample[LIFETIME] for sample in all_samples)
        process_peak = max(max(asr), decoder)
        path_peak = process_peak + sum(overhead)
        if (measured["asr_peak_bytes"] != max(asr) or measured["decoder_peak_footprint_bytes"] != decoder
                or measured["compact_combined_peak_bound_bytes"] != path_peak):
            raise ValueError(f"The portable peak does not match the measured process phases for {identity}.")
        time = measured["end_to_end_seconds"]
        if type(time) not in (int, float) or not isfinite(time) or time <= 0:
            raise ValueError(f"Invalid portable device latency for {identity}.")
        latencies.append(time)
        path_peaks.append(path_peak)
        serving_peaks.append(process_peak)
    host = evidence["host"]
    if not memory_number(host["physical_memory_bytes"]) or not host["hardware_model"]:
        raise ValueError("Missing portable device hardware identity.")
    return {"machine_bytes": host["physical_memory_bytes"], "hardware_model": host["hardware_model"],
            "peak_physical_footprint_bytes": max(serving_peaks), "compact_path_peak_upper_bound_bytes": max(path_peaks),
            "workload_ids": order, "measured_routes": len(order), "median_end_to_end_seconds": median(latencies),
            "p95_end_to_end_seconds": sorted(latencies)[ceil(0.95 * len(latencies)) - 1]}
