"""Route spoken multiple-choice answers using consistency across choice orders."""

from __future__ import annotations

from dataclasses import dataclass
import re


LETTERS = "ABCD"
ANSWER_INSTRUCTION = "Answer the spoken multiple-choice question with only A, B, C, or D."
_MARKER = re.compile(r"(?<!\w)([a-d])\b[.,:)\-]?\s+", re.IGNORECASE)
_PUNCTUATED_MARKER = re.compile(r"(?<!\w)([a-d])\b[.,:)\-]\s+", re.IGNORECASE)
_TRAILER = re.compile(r"\b(?:what is the answer|which (?:option|choice) is correct|select one of the following)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Decision:
    answer: str | None
    reason: str
    forward: str | None = None
    reversed: str | None = None


def selected_choice(response):
    choice = (response or "").strip("*() .\n\t").upper()
    return choice if len(choice) == 1 and choice in LETTERS else None


def choices_from_transcript(transcript):
    body = _TRAILER.split(transcript, maxsplit=1)[0].strip()
    for pattern in (_PUNCTUATED_MARKER, _MARKER):
        group = []
        for match in reversed(list(pattern.finditer(body))):
            if match[1].upper() == LETTERS[3 - len(group)]:
                group.append(match)
                if len(group) == len(LETTERS):
                    break
        if len(group) != len(LETTERS):
            continue
        group.reverse()
        question = body[:group[0].start()].strip(" ,")
        choice_ends = [match.start() for match in group[1:]] + [len(body)]
        choices = tuple(body[match.end():end].strip(" ,;.?!") for match, end in zip(group, choice_ends))
        if question and all(choices):
            return question, choices
    return None


def choice_prompt(question, choices):
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices))
    return f"{ANSWER_INSTRUCTION}\n\n{question}\n{options}"


def assess(transcript, ask):
    parsed = choices_from_transcript(transcript)
    if parsed is None:
        return Decision(None, "unparsed_choices")
    question, choices = parsed
    forward = selected_choice(ask(choice_prompt(question, choices)))
    if forward is None:
        return Decision(None, "invalid_answer")
    reversed_choice = selected_choice(ask(choice_prompt(question, choices[::-1])))
    if reversed_choice is None:
        return Decision(None, "invalid_answer", forward)
    original_choice = LETTERS[::-1][LETTERS.index(reversed_choice)]
    if forward != original_choice:
        return Decision(None, "choice_order_disagreement", forward, original_choice)
    return Decision(forward, "small_model_agreement", forward, original_choice)
