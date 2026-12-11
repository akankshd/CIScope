import re

TIME_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"
)

HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{32,64}\b")

UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

UNIX_PATH_RE = re.compile(r"(?<![\w.:/])/(?:[\w.+@-]+/)+([\w.+@-]+)")
WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\\\s\"']+\\)+([^\\\s\"':]+)")

LINE_WORD_RE = re.compile(r"\bline \d+", re.IGNORECASE)
LINE_COLON_RE = re.compile(r":\d+:")

DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|s|secs?|seconds?)\b")

IP_PORT_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}:\d+\b|\blocalhost:\d+\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

LONG_NUM_RE = re.compile(r"\b\d{4,}\b")

WHITESPACE_RE = re.compile(r"\s+")


def normalize(text):
    text = TIME_RE.sub("<TIME>", text)
    text = HEX_RE.sub("<HEX>", text)
    text = UUID_RE.sub("<UUID>", text)
    text = UNIX_PATH_RE.sub(r"<PATH>/\1", text)
    text = WIN_PATH_RE.sub(r"<PATH>/\1", text)
    text = LINE_WORD_RE.sub("line <N>", text)
    text = LINE_COLON_RE.sub(":<N>:", text)
    text = DURATION_RE.sub("<DUR>", text)
    text = IP_PORT_RE.sub("<IP>:<PORT>", text)
    text = IP_RE.sub("<IP>", text)
    text = LONG_NUM_RE.sub("<NUM>", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text
