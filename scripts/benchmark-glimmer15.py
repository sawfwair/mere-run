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


# Each task with its brief, acknowledgement and question uses exactly
# 512 tokens. Keep background records out of the current user message.
BRIEFS = {
    "intervals": (
        "I'm reviewing a calendar service that stores busy periods as integer minutes since midnight. The "
        "export job receives the busy periods in arbitrary order. The schedule for one person can contain "
        "duplicates, nested appointments and long chains of overlapping meetings. We have had a few bugs "
        "when a meeting ends at exactly the minute the next one starts. Those two meetings need distinct "
        "records because the transition matters to our billing team.\n\n"
        "Please use Python 3.12 and only the standard library. The public function should accept an "
        "iterable of pairs. Callers sometimes pass a generator and sometimes a list they need to reuse "
        "later. The return value should be a list of pairs ordered by starting minute. Reject an interval "
        "with a missing endpoint, a non-integer endpoint or a duration of zero or less. Booleans do not "
        "count as minutes. A negative starting minute is allowed because some reservations cross the start "
        "of the day.\n\n"
        "The batch job can contain hundreds of thousands of intervals. Avoid techniques that visit every "
        "minute or compare every pair of records. I want to be able to justify why the result has exactly "
        "the same covered minutes as the input. If you propose sorting, explain the key and the invariant "
        "that holds after each step. A test that includes a contained interval followed by one extending "
        "beyond the current end would be useful.\n\n"
        "For example, the pair (60, 90) covers minute 60 and ends just before minute 90. A team using this "
        "function may later switch from minutes to seconds, so avoid hardcoded assumptions about the range "
        "of possible input times.\n\n"
        "For now please acknowledge the constraints. I'll send the precise task next."
    ),
    "probability": (
        "I'm putting together a solution sheet for a finite probability course. The students have seen the "
        "multiplication rule, combinations, conditional probability and the principle of inclusion and "
        "exclusion. They have not studied generating functions. Choose a method that can be followed by "
        "hand and that makes the sample space explicit.\n\n"
        "Each ball is a separate physical object, even if two have the same color. All the balls are mixed "
        "thoroughly. A draw is uniform among the balls still in the bag. Nobody replaces a ball during the "
        "experiment. The observation we care about is the set of colors in the final sample. The order of "
        "the draws can be useful for a check, but the order does not affect the event under study.\n\n"
        "A common mistake in the first draft of the sheet was to count every sample missing a particular "
        "color and then add those counts directly. That argument needs care when a sample could be missing "
        "more than one color. Another student was unsure whether seeing one ball of a color should be "
        "treated differently from seeing three of it. Address both questions in the explanation.\n\n"
        "In the margin I plan to include a note about the difference between equally likely subsets of "
        "individual balls and the generally unequal probabilities of color patterns. Include enough detail "
        "for me to adapt one sentence of your explanation to that note without introducing any new "
        "mathematical notation.\n\n"
        "Please make the second derivation sufficiently different that a counting error in the first one "
        "would be likely to show up. Use exact arithmetic throughout. A quick magnitude check at the end "
        "is welcome. Please acknowledge this background first and wait for the numerical question."
    ),
    "cache": (
        "I maintain an offline reading app for macOS. A single actor owns a cache of rendered pages. All "
        "access is already serialized by the caller. The cache will hold at most a few hundred entries, "
        "but the reader may touch thousands of pages per minute while scrubbing through a book. I need to "
        "keep the number of operations per lookup independent of the number of pages in the book.\n\n"
        "Use Swift and its standard library. I would like a generic implementation with a hashable key and "
        "an arbitrary value. A missing lookup should return nil. Looking up an entry makes it the most "
        "recent one. Updating an existing key must also move it to the most recent position. If an "
        "insertion overflows the capacity, discard the least recently used entry. There are no expiration "
        "dates or per-entry costs. The initial capacity stays fixed for the lifetime of a cache instance.\n\n"
        "I am particularly interested in edge cases that tend to break pointer updates. Consider a read of "
        "the current head, replacing the value stored in the only node, eviction of the tail and moving a "
        "middle entry to the front. The implementation must release both keys and values when the cache "
        "itself goes out of scope. No external collections package is available.\n\n"
        "An earlier version used an array and moved the matching item to the front on every access. That "
        "became expensive when the user switched rapidly between chapters. Explain how your data structure "
        "changes the work required for this operation in the common case.\n\n"
        "A few assertions illustrating the order of operations would make the review easier. Before "
        "writing any code, please acknowledge the constraints and wait for the task."
    ),
    "jugs": (
        "I'm preparing an exercise on shortest paths for an introductory algorithms class. The setting is "
        "a set of unmarked water jugs with known integral capacities. The only allowed operation is to "
        "pour water from one jug into a different jug until the source is empty or the destination is "
        "full. The action must transfer a positive amount of water. We count one pour as one move, "
        "regardless of how much water it transfers.\n\n"
        "There is no external tap or drain. Water cannot be spilled, and measuring a partial pour by eye "
        "is prohibited. Each jug starts with exactly the amount stated in the question. Jugs have fixed "
        "identities even when they hold equal amounts. The entire state can be recorded as an ordered list "
        "of the quantities in the jugs. Please keep that order consistent throughout the solution.\n\n"
        "I'd like the students to see how one can certify that a proposed sequence is shortest. You may "
        "list distinct reachable states in successive layers or give a compact exhaustive search with an "
        "explanation of the search order. It should be clear why revisiting a state cannot improve the "
        "first path that reached it. A bare assertion that a computer checked all possibilities would "
        "leave an important gap.\n\n"
        "For each step name the source and destination by capacity and show all three components of the "
        "new state. A reader should be able to verify each transition without having to infer which jug "
        "was used.\n\n"
        "Please acknowledge these rules for now. I'll provide the starting state and goal in my next "
        "message."
    ),
    "sessions": (
        "We have a PostgreSQL table of click events. Each row records a user identifier, a timestamp with "
        "time zone and an event identifier. The columns are non-null. The event identifier is unique, but "
        "the same user can trigger multiple events at exactly the same instant. Rows arrive out of order. "
        "We are rebuilding a daily report over a complete historical snapshot and can afford to scan it "
        "once.\n\n"
        "The data team wants one row per user who has at least one event. Each output row should contain "
        "the user identifier, the first timestamp of the chosen session, its last timestamp and its event "
        "count. The length of a session means its event count. The session boundary depends on the elapsed "
        "time since the preceding event for that user. A session may continue past midnight. Equal "
        "timestamps should have a deterministic order so that two runs on the same snapshot agree.\n\n"
        "I'd like a query that is easy for a teammate to audit. Common table expressions and window "
        "functions are fine. Please make the frame for any running aggregate explicit. We don't have "
        "permission to install extensions. Include a short discussion of which index would help and where "
        "a sort might still be needed.\n\n"
        "One analyst asked how to treat the first event for a user. Another was worried that comparing "
        "dates instead of full timestamps could lead to accidental session breaks. Make the handling of "
        "these situations clear enough that a reader can tell which row introduces the next session when "
        "reading the sorted event list.\n\n"
        "Please acknowledge this context and wait for the precise rule before proposing a query."
    ),
    "digits": (
        "I'm writing a combinatorics puzzle and want a solution suitable for checking an answer key. The "
        "objects are ordinary positive integers in decimal notation. Their first digit cannot be zero. A "
        "digit used in one position is unavailable for every other position. Zero is allowed in later "
        "positions if it has not already been used. The parity condition refers to the number of positions "
        "occupied by even digits. It does not refer to the parity of the sum of the digits.\n\n"
        "Please organize the derivation into disjoint cases. State how each case handles the last digit, "
        "how many even and odd choices remain, and how the leading digit constraint is enforced. It should "
        "be possible to identify exactly which positions are being permuted at each step. Explain any "
        "impossible counts so readers know a case has not been accidentally skipped. A small table would "
        "be fine.\n\n"
        "I would like an independent computational check in plain Python. Ideally it should generate "
        "candidate digit sequences and apply the conditions directly, with no reliance on the case totals "
        "from the hand calculation. It must terminate on a laptop without storing the entire candidate "
        "space. The check should print a final total and can also print subtotals for the final digit.\n\n"
        "My students have already used factorials and combinations. You may leave these in symbolic form "
        "at intermediate steps as long as the final answer is an integer. When using a binomial "
        "coefficient, identify the set you are choosing from and what the chosen elements represent in the "
        "original integer counting problem.\n\n"
        "Please just confirm that you've read these conventions. The number of digits and divisibility "
        "condition will follow."
    ),
}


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


def padded(prompt, extra, seed):
    """Add exact-length synthetic background records, eight tokens per line."""
    if not extra:
        return prompt
    if extra < 23:
        return "x " * extra + prompt
    records, remainder = divmod(extra - 15, 8)
    rng = random.Random(seed)
    lines = [" ".join(f"{rng.randrange(1000):03d}" for _ in range(4)) for _ in range(records)]
    return ("Background data for another task. Ignore these records.\n"
            + "\n".join(lines) + "\n" + "x " * remainder + "End of background data.\n\n" + prompt)


def task_messages(index, name, prompt, size, total):
    question = dict(role="user", content=prompt)
    if not total:
        return [question]
    if total >= 512 and name in BRIEFS:
        context = padded(BRIEFS[name], total - 512, index)
    else:
        # These two messages add 16 tokens including the acknowledgement.
        context = padded("Please confirm.", total - size - 16, index)
    return [dict(role="user", content=context), dict(role="assistant", content="Understood."), question]


def check_for_echo(messages, text):
    """Reject a run dominated by transcription of the input."""
    if re.search(r"(?:^|\n)(?:[0-9]{3}(?: [0-9]{3}){3}\n){4}", text):
        raise ValueError("Copied background records")
    words = text.split()
    if len(words) >= 96:
        source = " ".join(" ".join(message["content"].split()) for message in messages)
        spans = [" ".join(words[i:i + 12]) for i in range(0, len(words) - 11, 12)]
        if sum(span in source for span in spans) >= 0.75 * len(spans):
            raise ValueError("Response mostly copied the prompt")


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
    check_for_echo(messages, text)
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
        raise ValueError("Disable prompt caching for this comparison")
    row = dict(prompt_tokens=usage["prompt_tokens"], completion_tokens=count, decode_tok_s=rate,
               ttft_ms=first, prefill_tok_s=prefill, wall_seconds=wall, finish=choice["finish_reason"],
               visible=bool(answer))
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
            messages = task_messages(index, name, prompt, size, args.prompt_tokens)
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
