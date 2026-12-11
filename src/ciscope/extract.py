import re

MAX_RAW_CHARS = 2000
FALLBACK_LINES = 40

TIMESTAMP_RE = re.compile(r"^﻿?\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z ?", re.MULTILINE)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

SUMMARY_RE = re.compile(r"^(?:\[gw\d+\] \[\s*\d+%\] )?(FAILED|ERROR|PASSED) (\S+::.+?)(?: - .*)?\s*$")
VERBOSE_RE = re.compile(r"^(\S+::\S+) (PASSED|FAILED|ERROR)\b")
SECTION_RE = re.compile(r"^_{3,} (.+?) _{3,}$")
CAPTURED_RE = re.compile(r"^-{3,} Captured .* -{3,}$")
SEPARATOR_RE = re.compile(r"^={5,}")
E_LINE_RE = re.compile(r"^E\s+")
TEST_SECTION_RE = re.compile(r"^(?:\w+\.)*test\w*(?:\[.*\])?$")
EXIT_CODE_MARK = "##[error]Process completed with exit code"


def strip_timestamps(log_text):
    return TIMESTAMP_RE.sub("", log_text)


def clean_lines(log_text):
    lines = []
    for line in strip_timestamps(ANSI_RE.sub("", log_text)).splitlines():
        if line.startswith("##[endgroup]"):
            continue
        if line.startswith("##[group]"):
            line = line[len("##[group]"):]
        lines.append(line.rstrip())
    return lines


def truncate(text):
    if len(text) <= MAX_RAW_CHARS:
        return text
    return text[-MAX_RAW_CHARS:]


def parse_sections(lines):
    sections = {}
    name = None
    body = []
    in_captured = False
    for line in lines:
        header = SECTION_RE.match(line)
        if header or SEPARATOR_RE.match(line) or line.startswith("##[error]"):
            if name and body:
                sections[name] = "\n".join(body).strip()
            name = header.group(1) if header else None
            body = []
            in_captured = False
            continue
        if name is None:
            continue
        if CAPTURED_RE.match(line):
            in_captured = True
        if not in_captured:
            body.append(line)
    if name and body:
        sections[name] = "\n".join(body).strip()
    return sections


def section_key(test_id):
    return test_id.split("::", 1)[1].replace("::", ".")


def extract_failures(log_text):
    lines = clean_lines(log_text)
    sections = parse_sections(lines)

    summary = {}
    for line in lines:
        match = SUMMARY_RE.match(line)
        if match and match.group(1) != "PASSED" and match.group(2) not in summary:
            summary[match.group(2)] = line

    failures = []
    used_sections = set()
    for test_id, line in summary.items():
        key = section_key(test_id)
        for prefix in ("", "ERROR at setup of ", "ERROR at teardown of "):
            if prefix + key in sections:
                used_sections.add(prefix + key)
                failures.append({"test_name": test_id, "raw_text": truncate(sections[prefix + key])})
                break
        else:
            failures.append({"test_name": test_id, "raw_text": truncate(line)})

    for name, text in sections.items():
        if name in used_sections:
            continue
        has_e_line = any(E_LINE_RE.match(l) for l in text.splitlines())
        if has_e_line or "Error" in text:
            test = re.sub(r"^ERROR at (?:setup|teardown) of ", "", name)
            test_name = test if TEST_SECTION_RE.match(test) else ""
            failures.append({"test_name": test_name, "raw_text": truncate(name + "\n" + text)})

    if failures:
        return failures

    e_lines = [line for line in lines if E_LINE_RE.match(line)]
    if e_lines:
        return [{"test_name": "", "raw_text": truncate("\n".join(e_lines))}]

    for i, line in enumerate(lines):
        if line.startswith(EXIT_CODE_MARK):
            tail = lines[max(0, i - FALLBACK_LINES):i]
            return [{"test_name": "", "raw_text": truncate("\n".join(tail).strip())}]
    return []


def extract_test_outcomes(log_text):
    outcomes = {}
    for line in clean_lines(log_text):
        match = SUMMARY_RE.match(line)
        if match:
            status, test_id = match.group(1), match.group(2)
        else:
            match = VERBOSE_RE.match(line)
            if not match:
                continue
            test_id, status = match.group(1), match.group(2)
        outcome = "pass" if status == "PASSED" else "fail"
        if outcomes.get(test_id) != "fail":
            outcomes[test_id] = outcome
    return list(outcomes.items())
