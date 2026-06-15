import re
from difflib import SequenceMatcher

import pandas as pd

JUNK_ANSWERS = {
    "pmi: skip",
    "pmi: don't know",
    "pmi: prefer not to answer",
    "pmi: other",
    "pmi: dont know",
    "",
}


def _normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def strip_question_from_answer(question: str, answer: str) -> str:
    """Remove repetitive question text embedded within the answer string."""
    if not isinstance(answer, str):
        answer = "" if pd.isna(answer) else str(answer)
    if not isinstance(question, str):
        question = "" if pd.isna(question) else str(question)

    qn = _normalize_whitespace(question)
    an = _normalize_whitespace(answer)

    if not an:
        return ""

    # Remove exact question occurrences anywhere in the answer.
    cleaned = re.sub(re.escape(qn), "", an, flags=re.IGNORECASE).strip(" -:;,. ")

    # Strip a long leading overlap between the answer and the question.
    if cleaned == an or cleaned.lower().startswith(qn.lower()[:10]):
        m = SequenceMatcher(None, qn.lower(), an.lower())
        lead = max(
            (b for b in m.get_matching_blocks() if b.b == 0),
            key=lambda b: b.size,
            default=None,
        )
        if lead and lead.size >= max(10, int(0.3 * len(qn))):
            cleaned = an[lead.size :].lstrip(" -:;,. ")

    # If separators exist and the cleaned value is empty or trivial, take the tail segment.
    if (":" in an or " - " in an) and (not cleaned or cleaned.lower() in qn.lower()):
        tail = re.split(r"(?:\?\s*-\s*| - |:)", an)[-1].strip(" -:;,. ")
        if tail and tail.lower() not in JUNK_ANSWERS:
            cleaned = tail

    return _normalize_whitespace(cleaned)


def clean_answer(question: str, answer) -> str:
    """Return a cleaned answer string, or empty string for junk/missing values."""
    if pd.isna(answer):
        return ""
    answer = str(answer).strip()
    if answer.lower() in JUNK_ANSWERS:
        return ""
    return strip_question_from_answer(question, answer)


def build_clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply answer cleaning and return a filtered copy with clean_answer and qa_text columns."""
    out = df.copy()
    out["clean_answer"] = out.apply(
        lambda row: clean_answer(row["question"], row["answer"]), axis=1
    )
    out = out[out["clean_answer"].str.len() > 0].copy()
    out["qa_text"] = (
        "Q: " + out["question"].fillna("").astype(str).str.strip()
        + " A: " + out["clean_answer"]
    )
    return out
