import re

# Source numbers are local to one answer, even within the same conversation.
SOURCE_MARKER = re.compile(
    r"(?:\[|【)\s*sources?\s*[:#]?\s*(\d+(?:\s*[,;]\s*(?:source\s*)?\d+)*)\s*(?:\]|】)",
    re.IGNORECASE,
)
