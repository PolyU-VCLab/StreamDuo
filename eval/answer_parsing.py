"""Parse final answers using the benchmark runs' MCQ policy (version 3)."""
import re


def extract_mcq_answer(response, labels=tuple('ABCDE')):
    if response is None:
        return None
    text = str(response).strip()
    # Ignore completed internal reasoning, preserving only the actual answer.
    if '</think>' in text:
        text = text.rsplit('</think>', 1)[-1].strip()
    text = re.sub(r'\*\*|__|`', '', text)
    # A parenthetical note after a selected option is not a new answer.
    text = re.sub(r'\n\s*\(Note:.*\)\s*$', '', text, flags=re.IGNORECASE | re.DOTALL).strip()
    allowed = {str(v).upper() for v in labels}

    def normalize(value):
        value = chr(64 + int(value)) if value.isdigit() else value.upper()
        return value if value in allowed else None

    # Final standalone label, or label followed by its option text. Do not
    # interpret the last row of a multi-option list as a selected answer.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    bare = r'[\(（]?([A-Ea-e1-5])[\)）]?[.。!！]?'
    match = re.fullmatch(bare, lines[-1])
    if match:
        return normalize(match[1])

    # Anchors require a selected answer, not merely 'Option A is incorrect'.
    anchor = re.compile(
        r'(?:\b(?:(?:the|my)\s+)?(?:(?:final|correct|best|most\s+(?:accurate|appropriate))\s+)?'
        r'(?:answer|option|choice)\s*(?:is\s*:?|would\s+be\s*:?|should\s+be\s*:?|:|=)\s*'
        r'(?:option\s*)?|\b(?:I\s+(?:choose|select)|I\s+would\s+(?:choose|select))\s+|'
        r'(?:最终答案|正确答案|答案)\s*(?:是|为)?\s*[:：]?\s*)'
        r'[\(（]?([A-Ea-e1-5])\b', re.IGNORECASE)
    refusals = list(re.finditer(r'\b(?:none|neither)\s+of\s+(?:(?:the|these|provided|given)\s+)*(?:above|options)\b|\b(?:correct\s+)?answer\s+is\s+not\s+(?:listed|among)', text, re.IGNORECASE))
    matches = list(anchor.finditer(text))
    if matches:
        last = matches[-1]
        if refusals and refusals[-1].start() > last.end():
            return None
        tail = text[last.end():]
        if last[1] == 'a' and re.match(r'\s+\w', tail):
            return None
        if re.match(r'\s*(?:or|and|/|,)\s*(?:option\s*)?[\(（]?[A-Ea-e1-5]\b', tail):
            return None
        return normalize(last[1])

    option_line = re.compile(r'^\(?([A-E1-5])[.)、：:]\s+\S')
    option_lines = [m for line in lines if (m := option_line.match(line))]
    last = option_line.match(lines[-1])
    if last:
        # Numbered reasoning steps are not competing letter options.
        same_kind = [m for m in option_lines if m[1].isdigit() == last[1].isdigit()]
        if len(same_kind) == 1:
            return normalize(last[1])
    first = re.fullmatch(bare, lines[0]) or option_line.match(lines[0])
    if first and len(option_lines) <= 1 and not refusals:
        return normalize(first[1])
    return None
