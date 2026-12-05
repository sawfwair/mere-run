"""Route conversations when the final request depends on a spoken repair."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re


POLICY_PATH = Path(__file__).resolve().parents[2] / "Sources/MereRunCLI/VoiceRouting/policy.json"
POLICY = json.loads(POLICY_PATH.read_text())
REPAIR_PATTERNS = re.compile(POLICY["repairPattern"], re.IGNORECASE)
EXPLICIT_REVERSAL = re.compile(POLICY["reversalPattern"], re.IGNORECASE)
STATE_RECALL = re.compile(POLICY["recallPattern"], re.IGNORECASE)
EXPLICIT_AUDIO_CUE = re.compile("|".join([POLICY["soundPattern"], *POLICY.get("acousticReferencePatterns", [])]), re.IGNORECASE)
ORDER_REVISION = re.compile(POLICY["revisedOrderPattern"], re.IGNORECASE)
ORDER_TOTALS = re.compile(POLICY["orderTotalsPattern"], re.IGNORECASE)
EXACT_VALUES = re.compile(POLICY["exactValuesPattern"], re.IGNORECASE)
DETECTOR_PROMPT = POLICY["instruction"]
EARLIER_EDIT_PROMPT = POLICY["earlierEditInstruction"]
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Decision:
    reason: str
    turn: int | None = None
    evidence: str | None = None

    @property
    def keep_small(self):
        return self.reason in {"no_correction_detected", "settled_earlier_edit", "tentative_alternative"}


def compact_reply_instruction(final, policy=POLICY, *, turn_count=1):
    if turn_count > 1 and (contextual := policy.get("contextualReplyInstruction")):
        return contextual
    base = policy["replyInstruction"]
    pattern = policy.get("recapPattern")
    return base + policy["recapInstruction"] if pattern and re.search(pattern, final, re.IGNORECASE) else base


def transcript_for_compact_reply(transcript, policy=POLICY):
    rules = policy.get("resolvedWithdrawalPatterns")
    if rules is None or re.search(rules["quoted"], transcript, re.IGNORECASE):
        return transcript
    bounds = [0] + [match.end() for match in SENTENCE_BREAK.finditer(transcript)] + [len(transcript)]
    passages = [transcript[start:end].strip() for start, end in zip(bounds, bounds[1:])]
    withdrawals = [
        index for index, passage in enumerate(passages)
        if re.match(rules["withdrawal"], passage, re.IGNORECASE)
    ]
    if not withdrawals:
        return transcript_with_resolved_count(transcript, policy)
    if len(withdrawals) != 1:
        return transcript
    (index,) = withdrawals
    if (index == 0 or not re.match(rules["exchange"], passages[index - 1], re.IGNORECASE)
            or not any(re.match(rules["resume"], passage, re.IGNORECASE) for passage in passages[index + 1:])):
        return transcript
    return transcript[:bounds[index - 1]] + transcript[bounds[index + 1]:]


def transcript_with_resolved_count(transcript, policy):
    rules = policy.get("resolvedCountPatterns")
    if rules is None:
        return transcript
    words = ["zero", *policy["shortWordCountNames"]]
    alternatives = "|".join(words)
    frames = list(re.finditer(rules["frame"].replace("{numberWords}", alternatives), transcript, re.IGNORECASE))
    if len(frames) != 2:
        return transcript
    original, revised = frames
    prefix = transcript[:original.start()].rstrip()
    if prefix and prefix[-1] not in ",.!?;":
        return transcript
    context = transcript[original.end():revised.start()]
    tail = transcript[revised.end():]
    between = re.fullmatch(rules["between"].replace("{numberWords}", alternatives), context, re.IGNORECASE)
    if (between is None or not re.search(rules["reference"], between[1], re.IGNORECASE)
            or not re.match(rules["tail"], tail, re.IGNORECASE)):
        return transcript
    original_count, revised_count = original[1], revised[1]
    first = words.index(original_count.lower()) if original_count.isalpha() else int(original_count)
    second = words.index(revised_count.lower()) if revised_count.isalpha() else int(revised_count)
    if first == second:
        return transcript
    return transcript[:original.start(1)] + revised_count + transcript[original.end(1):]


def label_passages(dialogue):
    passages = {}
    numbered = []
    turn = 0
    for message in dialogue:
        if message["role"] != "user":
            numbered.append(message)
            continue
        turn += 1
        content = []
        for passage in SENTENCE_BREAK.split(message["content"].strip()):
            identifier = f"E{len(passages) + 1}"
            passages[identifier] = turn, passage
            content.append({"evidence": identifier, "text": passage})
        numbered.append({"role": "user", "user_turn": turn, "passages": content})
    return numbered, passages


def parse_verdict(raw, passages):
    line = raw.strip().strip("`*").strip().upper()
    if line == "CLEAR":
        return Decision("no_correction_detected")
    match = re.fullmatch(r"(EDIT|INTERRUPTION)\s+(E[1-9]\d*(?:,\s*E[1-9]\d*)*)[.!]?", line)
    if match is None:
        return None
    identifiers = [part.strip() for part in match[2].split(",")]
    if not all(identifier in passages for identifier in identifiers):
        return None
    cited = [passages[identifier] for identifier in identifiers]
    turn, evidence = cited[0]
    if match[1] == "INTERRUPTION":
        return Decision("contributing_interruption", turn, evidence)
    newest_first = (passages[identifier] for identifier in sorted(identifiers, key=lambda value: int(value[1:]), reverse=True))
    corrections = [(turn, text) for turn, text in newest_first
                   if not re.search(POLICY["tentativeAlternativePattern"], text, re.I) or REPAIR_PATTERNS.search(text)]
    if not corrections:
        return Decision("tentative_alternative", turn, evidence)
    candidate_turn, latest_text = corrections[0]
    text = next((text for turn, text in corrections if turn == candidate_turn and REPAIR_PATTERNS.search(text)), latest_text)
    return Decision("spoken_correction", candidate_turn, text)


def assess(dialogue, classify, review_earlier=None):
    """Return a routing decision from user and assistant text messages."""
    transcripts = [message["content"] for message in dialogue if message["role"] == "user"]
    for number, transcript in enumerate(transcripts, 1):
        if not transcript.strip():
            return Decision("empty_transcript", number)
    final = transcripts[-1]
    cue = EXPLICIT_AUDIO_CUE.search(final)
    if cue:
        return Decision("explicit_audio_cue", len(transcripts), cue[0])
    revision = ORDER_REVISION.search(final)
    if len(transcripts) > 1 and revision and ORDER_TOTALS.search(final):
        return Decision("revised_totals", len(transcripts), revision[0])
    reversal = EXPLICIT_REVERSAL.search(final)
    if reversal and (STATE_RECALL.search(final) or len(list(REPAIR_PATTERNS.finditer(final))) > 1):
        return Decision("stacked_spoken_corrections", len(transcripts), reversal[0])

    numbered, passages = label_passages(dialogue)
    payload = json.dumps(numbered, ensure_ascii=False)
    decision = parse_verdict(classify(payload), passages)
    if decision is None:
        decision = parse_verdict(classify(POLICY["retryPrefix"] + payload), passages)
    if decision is None:
        return Decision("invalid_detector_output")
    if (review_earlier and decision.reason == "spoken_correction" and decision.turn < len(transcripts)
            and not EXACT_VALUES.search(final) and review_earlier(payload) == "TEXT"):
        return Decision("settled_earlier_edit", decision.turn, decision.evidence)
    return decision
