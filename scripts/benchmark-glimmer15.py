#!/usr/bin/env python3
"""Batch-one Glimmer 1.5 decode comparison against one warm loopback server.

Run once per engine. Capture one JSONL file per invocation. No model outputs
or reasoning are logged. See docs/benchmarks/glimmer-1.5-m5-max.md.
"""

import argparse
import hashlib
import http.client
import json
import math
import random
import re
import statistics
import time

# Prompt counts include the official chat template, date and effort.
TASKS = (
    ("intervals", 181, "Write a Python function that merges overlapping half-open intervals, "
     "keeping adjacent intervals separate. Include a docstring, validate endpoints, and give three tests."),
    ("probability", 194, "A bag contains 5 red, 6 blue and 7 green balls. Four are drawn without replacement. "
     "Find the probability that exactly two colors occur. Give a simplified fraction and check it with another method."),
    ("cache", 185, "Design an LRU cache in Swift with O(1) expected get and put. Show working code, "
     "handle capacity zero, and explain how you avoid reference cycles."),
    ("jugs", 212, "You have a 3 liter, a 5 liter, and an 8 liter jug. Only the 8 liter jug starts full. "
     "Using only complete pours, how can you obtain exactly 4 liters in both of the larger jugs? "
     "Prove the solution uses the fewest pours."),
    ("sessions", 202, "Given an events(user_id, ts, event_id) table on PostgreSQL, return each user’s longest "
     "session. A gap longer than 30 minutes starts a session. Break ties by earliest start. "
     "Show the query and walk through an edge case."),
    ("digits", 193, "How many 7-digit positive integers have distinct digits, are divisible by five and "
     "contain an even number of even digits? Count zero as an even digit. Derive the result, "
     "then verify with executable Python."),
)


# This suite measures how long the user waits for a checked answer.
# Low effort and greedy decoding leave room for a complete response.
SHORT_ANSWERS = (
    ("interval_count", 211, "4",
     "Merge overlapping half-open intervals [1,5), [4,9), [9,11), [15,21), [14,16), [19,26), [30,35). "
     "Adjacent intervals must stay separate. How many merged intervals remain? Reply with just the "
     "integer."),
    ("dice", 190, "1/3",
     "Roll two fair six-sided dice. Given that their sum is even, what is the probability that they "
     "show the same number? Answer with only the reduced fraction, in the form a/b."),
    ("lru", 204, "EBC",
     "An initially empty LRU cache holds 3 keys. Access the keys A B C A D C B E in order, inserting "
     "any missing key. Which three keys remain, from most to least recently used? Reply with only the "
     "three letters, no spaces."),
    ("pour", 208, "2",
     "A 3-liter jug is empty and a 5-liter jug is full. Fill the small jug from the large one, empty "
     "the small jug, then pour all remaining water into the small jug. How many liters are there in "
     "the small jug? Reply with just the number."),
    ("session_count", 220, "4",
     "An event starts a new session if the gap from the last event is more than 30 minutes. Events in "
     "minutes since midnight are 1, 31, 45, 80, 110, 140, 169, 220, 252. How many events are in the "
     "longest session? Reply with just the number."),
    ("python_slice", 183, "igec",
     "In Python, what does print('abcdefghij'[8:1:-2]) output? Reply with just the output, without "
     "quotes or a code block."),
)


CODE_TASK = (
    "Design and implement an incremental JSON parser in Python using only the standard library. "
    "It must accept arbitrary byte chunks with UTF-8 split across calls. Reject duplicate keys, "
    "trailing commas, truncated Unicode escapes, invalid numbers, and invalid surrogate pairs. "
    "Derive a precise state machine and invariants. Include the complete implementation, an extensive "
    "runnable unittest suite, a differential test against json.loads and a complexity analysis."
)


class TimedResponse(http.client.HTTPResponse):
    # Python's standard chunked reader otherwise discards mere.run timing trailers.
    trailers = None

    def _read_and_discard_trailer(self):
        self.trailers = http.client.parse_headers(self.fp)


def task_messages(index, prompt, size, total):
    question = dict(role="user", content=prompt)
    if not total:
        return [question]
    # The earlier exchange costs 36 tokens with one three-digit value.
    # Each extra value and its preceding space or newline cost two tokens.
    # "Please" accounts for odd lengths without padding the current question.
    sample = ("Generate sample data for a parser. Use up to four three-digit values per row, "
              "separated by spaces. Return only numbers.")
    more, odd = divmod(total - size - 36, 2)
    if odd:
        sample = "Please " + sample[0].lower() + sample[1:]
    rng = random.Random(index)
    values = [f"{rng.randrange(1000):03d}" for _ in range(more + 1)]
    data = "\n".join(" ".join(values[i:i + 4]) for i in range(0, len(values), 4))
    return [dict(role="user", content=sample), dict(role="assistant", content=data), question]


def check_for_echo(messages, text):
    """Reject a run dominated by transcription of the input."""
    # Catch copied values even if the model reflows the original rows.
    if re.search(r"(?<!\d)(?:[0-9]{3}\s+){11}[0-9]{3}(?!\d)", text):
        raise ValueError("Copied background records")
    words = text.split()
    if len(words) >= 96:
        source = " ".join(" ".join(message["content"].split()) for message in messages)
        spans = [" ".join(words[i:i + 12]) for i in range(0, len(words) - 11, 12)]
        fraction = sum(span in source for span in spans) / len(spans)
        if fraction >= 0.60:
            raise ValueError("Response mostly copied the prompt")
        return fraction
    return None


def retrieval_prompt(length):
    """Put a unique record between similar distractors, outside the local attention window."""
    # 152 template tokens + 4 title + 3 x 14 marked records + 17 question
    count, remainder = divmod(length - 215, 8)
    rng = random.Random(length)
    lines = [" ".join(f"{rng.randrange(1000):03d}" for _ in range(4)) for _ in range(count)]
    marker = f"PEAR-{rng.randrange(1000):03d}-{rng.randrange(1000):03d}"
    lines.insert(count // 8, "The record labeled redwood contains marker LIME-913-536.")
    lines.insert(count // 3, f"The record labeled silverwood contains marker {marker}.")
    lines.insert(count * 3 // 4, "The record labeled rosewood contains marker KIWI-243-641.")
    question = "End of archive. Which marker belongs to silverwood? Reply with only the marker."
    prompt = "Archive index follows.\n" + "\n".join(lines) + "\n" + "x " * remainder + question
    return prompt, marker


def measure(args, prompt, cap, temperature=1, effort="high", fingerprint=False):
    messages = prompt if isinstance(prompt, list) else [dict(role="user", content=prompt)]
    request = dict(model=args.model, messages=messages, max_tokens=cap,
                   temperature=temperature, top_k=64, top_p=0.95, reasoning_effort=effort, stream=False)
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=43200)
    conn.response_class = TimedResponse
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", json.dumps(request),
                     {"Content-Type": "application/json", "x-muse-inference-timings": "1", "TE": "trailers"})
        with conn.getresponse() as response:
            body = json.load(response)
            wall = time.perf_counter() - start
            if response.status != 200 or "choices" not in body:
                raise RuntimeError(f"HTTP {response.status} {body.get('error')}")
            if body["model"] != args.model:
                raise ValueError(f"Requested {args.model}, received {body['model']}")
            headers = response.trailers or response.headers
            usage = body["usage"]
            count = usage["completion_tokens"]
            if args.engine == "meta":
                timing = json.loads(response.headers["x-muse-inference-timings"])
                rate, first = timing["decode_tok_s"], timing["ttft_ms"]
                prefill = timing["prefill_tok_s"]
            else:
                durations = dict(re.findall(r"(\w+);dur=([\d.]+)", headers["Server-Timing"]))
                rate, first = 1000 * count / float(durations["decode"]), float(durations["ttft"])
                prefill = 1000 * usage["prompt_tokens"] / float(durations["prefill"])
    finally:
        conn.close()
    choice = body["choices"][0]
    message = choice["message"]
    answer = (message.get("content") or "").strip()
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    text = reasoning + answer
    if choice["finish_reason"] not in ("length", "stop") or not 0 < count <= cap:
        raise ValueError(f"Unexpected completion of {count} tokens with reason {choice['finish_reason']}")
    if not text.strip() or not all(math.isfinite(t) and t > 0 for t in (rate, first, prefill)):
        raise ValueError("Empty output or invalid timing")
    if re.search(r"(.{12,80})\1{5}", text, flags=re.DOTALL):
        raise ValueError("Repetitive output")
    prompt_match = check_for_echo(messages, text)
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
        raise ValueError("Disable prompt caching for this comparison")
    row = dict(prompt_tokens=usage["prompt_tokens"], completion_tokens=count, decode_tok_s=rate,
               ttft_ms=first, prefill_tok_s=prefill, wall_seconds=wall, finish=choice["finish_reason"],
               visible=bool(answer))
    if prompt_match is not None:
        row["prompt_match_fraction"] = prompt_match
    if fingerprint:
        fields = [reasoning, message.get("content") or "", message.get("tool_calls"), choice["finish_reason"]]
        row["digest"] = hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()
    if args.engine in ("mere", "serial"):
        if headers.get("x-mere-kv-cache") != "global-q4-local-bf16":
            raise ValueError("Expected the packed global cache and BF16 sliding windows")
    if args.engine == "serial" and "x-mere-speculative-rounds" in headers:
        raise ValueError("Expected serial decoding with DFlash-2 disabled")
    if args.engine == "mere":
        rounds = int(headers.get("x-mere-speculative-rounds", 0))
        drafted = int(headers.get("x-mere-drafted-tokens", 0))
        accepted = int(headers.get("x-mere-accepted-draft-tokens", 0))
        # A round only shortens at the output cap. At least one anchor
        # is emitted each time, so each possible shortage occurs at most
        # once. Away from the cap all rounds must have the full width.
        width = args.proposals
        shortage = max(0, width - max(1, cap - count))
        full = width * rounds
        minimum = max(width, full - shortage * (shortage + 1) // 2)
        # A verified EOS or an unverified final anchor can differ by one.
        if not (rounds > 0 and 0 <= accepted <= drafted and minimum <= drafted <= full
                and abs(rounds + accepted - count) <= 1):
            raise ValueError(f"Expected a {width}-proposal DFlash-2 run without a serial fallback")
        row.update(rounds=rounds, drafted=drafted, accepted=accepted)
    return row, answer


def stream_code(args, tokenizer):
    """Drain the whole SSE response. Count the delivered text after timing ends."""
    request = dict(model=args.model, messages=[dict(role="user", content=CODE_TASK)], stream=True,
                   stream_options=dict(include_usage=True), temperature=args.temperature, top_k=64,
                   top_p=0.95, reasoning_effort=args.effort)
    if args.max_tokens is not None:
        request["max_tokens"] = args.max_tokens
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=3600)
    pieces = []
    done = False
    finish = usage = None
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", json.dumps(request), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Streaming request failed with HTTP {response.status}")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                event = json.loads(payload)
                if "error" in event or event.get("model") != args.model:
                    raise ValueError("Unexpected model or server error in stream")
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    stamp = time.perf_counter() - start
                    channels = (delta.get("reasoning_content") or delta.get("reasoning"), delta.get("content"))
                    pieces.extend((stamp, i, text) for i, text in enumerate(channels) if text)
        wall = time.perf_counter() - start
    finally:
        conn.close()
    if not (done and pieces and usage and finish in ("length", "stop") and usage["completion_tokens"] > 0):
        raise ValueError("Incomplete or empty stream")
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
        raise ValueError("Disable prompt caching for this comparison")
    first, last = pieces[0][0], pieces[-1][0]
    text = ["".join(t for at, j, t in pieces if j == i) for i in (0, 1)]
    prefix = ["".join(t for at, j, t in pieces if j == i and at - first <= 30) for i in (0, 1)]
    if not "".join(text).strip() or re.search(r"(.{12,80})\1{5}", "".join(text), flags=re.DOTALL):
        raise ValueError("Empty or repetitive stream")
    check_for_echo(request["messages"], "".join(text))
    # One SSE delta can contain several tokens. Join before encoding to avoid
    # counting text boundaries as tokens and exclude the first token at t=0.
    counts = [len(tokenizer.encode(channel, add_special_tokens=False).ids) for channel in prefix + text]
    answer_at = next((at for at, i, t in pieces if i == 1 and t.strip()), None)
    return dict(kind="stream", prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                first_text_ms=1000 * first, first_answer_s=answer_at, wall_seconds=wall, finish=finish,
                visible=bool(text[1].strip()), stream_seconds=last - first, deltas=len(pieces),
                reasoning_tokens_30s=counts[0], answer_tokens_30s=counts[1], text_tokens=sum(counts[2:]),
                text_tok_s_30s=(sum(counts[:2]) - 1) / 30 if last - first >= 30 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("meta", "mere", "serial"),
                        help="Use serial for a mere.run server with MERERUN_MUSE_GLIMMER_DFLASH=0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", help="Override the engine's default served id")
    parser.add_argument("--proposals", type=int, choices=range(1, 16), metavar="N",
                        help="Check the mere.run server's configured draft width (1–15, default 7)")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--retrieval", action="store_true",
                       help="Check exact recall at --prompt-tokens in place of the speed suite")
    suite.add_argument("--short-answers", action="store_true",
                       help="Require six exact, completed answers using low effort and greedy decoding")
    suite.add_argument("--stream-code", metavar="TOKENIZER_JSON",
                       help="Time 30 seconds of streamed coding using the official tokenizer and server output default")
    parser.add_argument("--temperature", type=float, default=1, choices=(0, 1))
    parser.add_argument("--fingerprint", action="store_true",
                        help="Include a digest of each response for greedy equivalence checks")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), default="high",
                        help="Reasoning effort for the speed suite. The accuracy checks use low effort.")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--pause-seconds", type=float, default=0,
                        help="Idle time before each measured request, excluded from request latency")
    parser.add_argument("--max-tokens", type=int, help="Output limit (default 512, omitted for --stream-code)")
    parser.add_argument("--prompt-tokens", type=int, help="Total input tokens including history (default 181–212)")
    args = parser.parse_args()
    if args.proposals is not None and args.engine != "mere":
        parser.error("--proposals checks the mere.run server's DFlash-2 counters")
    if args.engine == "mere" and args.proposals is None:
        args.proposals = 7
    if not math.isfinite(args.pause_seconds) or args.pause_seconds < 0:
        parser.error("--pause-seconds must be finite and nonnegative")
    if args.stream_code:
        if args.prompt_tokens is not None or args.fingerprint:
            parser.error("--stream-code uses one unpadded prompt and cannot fingerprint partial responses")
    elif args.max_tokens is None:
        args.max_tokens = 512
    if args.repetitions < 1 or (args.max_tokens is not None and args.max_tokens < 32):
        parser.error("Require at least one repetition and 32 output tokens")
    if args.prompt_tokens is not None and args.prompt_tokens < 256:
        parser.error("Require at least 256 padded input tokens")
    if args.retrieval and (args.prompt_tokens or 0) < 4096:
        parser.error("Use --retrieval with --prompt-tokens of at least 4096")
    if args.retrieval or args.short_answers:
        args.effort = "low"
        args.temperature = 0
    if args.fingerprint and args.temperature != 0:
        parser.error("--fingerprint requires greedy decoding (use --temperature 0)")
    if args.retrieval:
        args.repetitions = 1
    if not args.model:
        args.model = "glimmer_1_5" if args.engine == "meta" else "vision-chat-muse-glimmer-1.5-30b-int4"
    config = {**vars(args), "stream_code": bool(args.stream_code)}
    print(json.dumps(dict(kind="config", **config)), flush=True)
    _, answer = measure(args, "Reply with just the number. What is 17 times 19?", 96, 0, "low")
    if answer != "323":
        raise ValueError("Arithmetic smoke check failed")
    if args.retrieval:
        prompt, marker = retrieval_prompt(args.prompt_tokens)
        time.sleep(args.pause_seconds)
        row, answer = measure(args, prompt, args.max_tokens, args.temperature, args.effort, args.fingerprint)
        if row["prompt_tokens"] != args.prompt_tokens or row["finish"] != "stop" or answer != marker:
            raise ValueError(f"Retrieval failed at {row['prompt_tokens']} input tokens")
        print(json.dumps(dict(kind="retrieval", exact=True, **row)), flush=True)
        return
    measure(args, "Give a concise explanation of how a hash table handles a collision.", 64, args.temperature, args.effort)
    if args.stream_code:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(args.stream_code)
        for rep in range(args.repetitions):
            time.sleep(args.pause_seconds)
            print(json.dumps(dict(repetition=rep, **stream_code(args, tokenizer))), flush=True)
        return
    rows = []
    tasks = SHORT_ANSWERS if args.short_answers else [(name, size, None, prompt) for name, size, prompt in TASKS]
    for rep in range(args.repetitions):
        for index, (name, size, solution, prompt) in enumerate(tasks):
            expected = args.prompt_tokens or size
            time.sleep(args.pause_seconds)
            messages = task_messages(index, prompt, size, args.prompt_tokens)
            row, answer = measure(args, messages, args.max_tokens, args.temperature, args.effort, args.fingerprint)
            if row["prompt_tokens"] != expected:
                raise ValueError(f"Expected {expected} input tokens, received {row['prompt_tokens']}")
            if solution is not None:
                if row["finish"] != "stop" or answer != solution:
                    raise ValueError(f"Expected a complete, correct answer to {name}")
                row["exact"] = True
            rows.append(row)
            print(json.dumps(dict(kind="sample", task=name, repetition=rep, **row)), flush=True)
    print(json.dumps(dict(kind="summary", samples=len(rows),
                          median_request_s=statistics.median(r["wall_seconds"] for r in rows),
                          median_decode_tok_s=statistics.median(r["decode_tok_s"] for r in rows),
                          median_prefill_tok_s=statistics.median(r["prefill_tok_s"] for r in rows),
                          median_ttft_ms=statistics.median(r["ttft_ms"] for r in rows),
                          wall_tok_s=sum(r["completion_tokens"] for r in rows) / sum(r["wall_seconds"] for r in rows),
                          capped=sum(r["finish"] == "length" for r in rows),
                          with_visible_text=sum(r["visible"] for r in rows),
                          completed=sum(r["visible"] and r["finish"] == "stop" for r in rows))))


if __name__ == "__main__":
    main()
