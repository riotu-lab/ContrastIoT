"""Layer 2: LLM client, prompt templates and answer parsing.

Prompts: the flow features with their original feature names and values,
the labels of the retrieved attack-memory neighbours, and the allowed classes. One template per
dataset (WUSTL-EHMS-2020 uses a slightly different format). ``<name>_no_retrieval`` is the same
prompt without the neighbour section (ablation "without retrieval context").

Answers are parsed as JSON {attack_type, confidence, reasoning}. Labels written by the LLM are
mapped onto the dataset's class names ignoring case, spacing and punctuation (``canonical_label``);
an answer that cannot be parsed, or a label outside the class set, is rejected.
"""
from __future__ import annotations

import difflib
import json
import re

import requests

_BASE = {
    # CICIDS2017
    "cicids2017_v1": (
        "\n[INST] Use the following Network Flow data to classify the traffic.\n"
        "Allowed Classes: {classes}\n\n"
        "NETWORK FEATURES:\n{features}\n\n"
        "NEIGHBOR HINTS (from FAISS):\n{neighbors}\n\n"
        "TASK:\n1. Analyze the features (especially flow duration, packet lengths, and flags).\n"
        "2. Compare them against the Neighbor Hints.\n"
        "3. Provide a classification and a 'reasoning' string.\n\n"
        "CRITICAL: In your 'reasoning', you MUST cite at least two specific features "
        "(e.g., \"f10 is high\" or \"f1 has a value of 0.5\") and explain why they point to the attack type.\n\n"
        "Output ONLY valid JSON:\n{{\n  \"attack_type\": \"...\",\n  \"confidence\": 0.95,\n"
        "  \"reasoning\": \"The flow features show... (cite f-numbers here)\"\n}}\n[/INST]\n"
    ),
    # RT-IoT22 (same wording as CICIDS2017, different blank-line layout)
    "rtiot2022_v1": (
        "\n[INST] Use the following Network Flow data to classify the traffic.\n"
        "Allowed Classes: {classes}\n\n\n"
        "NETWORK FEATURES:\n{features}\n\n\n"
        "NEIGHBOR HINTS (from FAISS):\n{neighbors}\n\n\n"
        "TASK:\n1. Analyze the features (especially flow duration, packet lengths, and flags).\n"
        "2. Compare them against the Neighbor Hints.\n"
        "3. Provide a classification and a 'reasoning' string.\n\n\n"
        "CRITICAL: In your 'reasoning', you MUST cite at least two specific features "
        "(e.g., \"f10 is high\" or \"f1 has a value of 0.5\") and explain why they point to the attack type.\n\n\n"
        "Output ONLY valid JSON:\n{{\n  \"attack_type\": \"...\",\n  \"confidence\": 0.95,\n"
        "  \"reasoning\": \"The flow features show... (cite f-numbers here)\"\n}}\n[/INST]\n"
    ),
    # WUSTL-EHMS-2020
    "wustl_strict": (
        "\nYou are a STRICT IoMT intrusion classifier.\n\n"
        "Allowed attack types:\n{classes}\n\n"
        "Flow features (JSON):\n{features}\n\n"
        "Retrieved neighbor labels:\n{neighbors}\n\n"
        "Rules:\n- Choose ONLY from allowed attack types.\n- Output STRICT JSON only.\n"
        "- Confidence must be between 0 and 1.\n\n"
        "Format:\n{{\n  \"attack_type\": \"...\",\n  \"binary_class\": \"...\",\n"
        "  \"confidence\": 0.0,\n  \"reasoning\": \"...\"\n}}\n"
    ),
}


CITE_EXAMPLE_F = '(e.g., "f10 is high" or "f1 has a value of 0.5")'
CITE_EXAMPLE_N = '(e.g., "Flow Duration is high" or "SYN Flag Count has a value of 0.5")'
LABEL_ALIASES = {"ARP_poisoning": "ARP_poisioning"}


def _named(t: str) -> str:
    t = t.replace(CITE_EXAMPLE_F, CITE_EXAMPLE_N).replace("(cite f-numbers here)", "(cite feature names here)")
    t = t.replace("- Confidence must be between 0 and 1.\n",
                  "- Confidence must be between 0 and 1.\n"
                  "- In 'reasoning', cite at least two features by name and their values.\n")
    return t.replace("NETWORK FEATURES:", "NETWORK FEATURES (name: scaled value):") \
            .replace("Flow features (JSON):", "Flow features (JSON, name: scaled value):")


def _without_neighbours(t: str) -> str:
    t = t.replace("NEIGHBOR HINTS (from FAISS):\n{neighbors}\n\n\n", "") \
         .replace("NEIGHBOR HINTS (from FAISS):\n{neighbors}\n\n", "") \
         .replace("Retrieved neighbor labels:\n{neighbors}\n\n", "")
    t = t.replace("2. Compare them against the Neighbor Hints.\n3. Provide", "2. Provide")
    assert "{neighbors}" not in t
    return t


# Final prompts: real feature names instead of anonymous indices, and a citation rule
PROMPTS = {}
for _ds, _base in (("cicids2017", "cicids2017_v1"), ("rtiot2022", "rtiot2022_v1"), ("wustl_ehms2020", "wustl_strict")):
    PROMPTS[_ds] = _named(_BASE[_base])
    PROMPTS[f"{_ds}_no_retrieval"] = _without_neighbours(PROMPTS[_ds])


def build_prompt(template: str, features, neighbors, classes, round_features=None,
                 max_neighbor_hints=None, feature_names=None) -> str:
    """Prompt for one flow (features as {name: scaled value}, neighbour labels, allowed classes)."""
    keys = feature_names if feature_names is not None else [f"f{i}" for i in range(len(features))]
    if round_features is None:
        feature_dict = {k: float(v) for k, v in zip(keys, features)}
    else:
        feature_dict = {k: round(float(v), round_features) for k, v in zip(keys, features)}
    hints = list(dict.fromkeys(str(n) for n in neighbors))
    if max_neighbor_hints is not None:
        hints = hints[:max_neighbor_hints]
    kw = {"classes": [str(c) for c in classes], "features": json.dumps(feature_dict)}
    if "{neighbors}" in PROMPTS[template]:
        kw["neighbors"] = hints
    return PROMPTS[template].format(**kw)


def parse_response_strict(text: str) -> dict:
    """Extract the first {...} block and parse it as JSON; {} on failure."""
    try:
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        result = json.loads(match.group()) if match else {}
        return result if isinstance(result, dict) else {}
    except Exception:
        return {}


def parse_response(text: str) -> dict:
    """parse_response_strict, plus recovery of answers that are valid apart from illegal JSON escapes.

    With feature names in the prompt, Mistral often Markdown-escapes underscores inside JSON strings
    ("flow\\_duration", "ARP\\_poisoning"). '\\_' is not a legal JSON escape, so json.loads rejects
    the whole answer and the flow would be handled as unparseable (no label -> Layer 3).

    Recovery: '\\_' is read as '_', and any other illegal backslash escape as a literal backslash.
    Answers that already parse are returned unchanged, so results on clean answers are identical
    to the strict parser. Nothing is ever invented: an answer that is still not valid JSON gives {}.
    """
    first = parse_response_strict(text)
    if first:
        return first
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return {}
    s = match.group().replace("\\_", "_")
    s = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)
    try:
        result = json.loads(s)
        return result if isinstance(result, dict) else {}
    except Exception:
        return {}


def to_float(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _label_key(text) -> str:
    """Lower-case and drop every non-alphanumeric character ('Web Attack - XSS' -> 'webattackxss')."""
    return re.sub(r"[^0-9a-z]", "", str(text).lower())


def canonical_label(label, classes, cutoff: float = 0.9):
    """Map a label written by the LLM onto the dataset's own class string.

    1. LABEL_ALIASES (known spellings, e.g. RT-IoT22 'ARP_poisoning' -> 'ARP_poisioning');
    2. exact match -> unchanged;
    3. same string after ignoring case, spaces and punctuation -> that class
       ('arp poisioning', 'DoS-Hulk', 'Web Attack \u2013 XSS', 'NMAP_TCP_Scan', ...);
    4. otherwise the single closest class if its similarity (on the normalised strings) is
       >= `cutoff` AND strictly better than the runner-up (spelling variants such as
       'ARP_Poisonning'); ambiguous or distant labels are never forced onto a class;
    5. otherwise the label is returned unchanged (stripped) and stays outside the class list.
    None stays None. Without `classes` only steps 1 and 5 apply.
    """
    if label is None:
        return None
    text = str(label).strip()
    text = LABEL_ALIASES.get(text, text)
    if not classes:
        return text
    classes = [str(c) for c in classes]
    if text in classes:
        return text
    key = _label_key(text)
    if not key:
        return text
    for alias, target in LABEL_ALIASES.items():
        if key == _label_key(alias) and target in classes:
            return target
    same = [c for c in classes if _label_key(c) == key]
    if len(same) == 1:
        return same[0]
    scored = sorted(((difflib.SequenceMatcher(None, key, _label_key(c)).ratio(), c) for c in classes),
                    reverse=True)
    if scored and scored[0][0] >= cutoff and (len(scored) == 1 or scored[1][0] < scored[0][0]):
        return scored[0][1]
    return text


def parse_answer(text: str, classes=None):
    """(label mapped to a dataset class where possible, raw confidence, reasoning) of an LLM answer.

    `classes`: the dataset's class names. Every caller passes them, so LLM spellings that differ
    only in case, spacing, punctuation or a near-identical typo are matched to the class
    (canonical_label). Without `classes` only LABEL_ALIASES is applied.
    """
    p = parse_response(text)
    lab = canonical_label(p.get("attack_type"), classes)
    return lab, to_float(p.get("confidence", 0.0)), str(p.get("reasoning", ""))


class LLMError(RuntimeError):
    """An Ollama call that failed or returned no text."""


class OllamaClient:
    """Minimal client for a local Ollama server (``/api/chat``, non-streaming).

    Failures RAISE LLMError (timeouts, HTTP errors, empty answers): callers decide whether to
    retry. A failed call is never turned silently into an empty answer.
    """

    def __init__(self, model: str, url: str, options: dict | None = None, timeout: int = 60):
        self.model, self.url, self.options, self.timeout = model, url, options or {}, timeout

    def __call__(self, prompt: str) -> str:
        try:
            r = requests.post(self.url, json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": self.options,
            }, timeout=self.timeout)
            r.raise_for_status()
            text = r.json().get("message", {}).get("content", "")
        except Exception as e:                      # noqa: BLE001 -- any transport / server error
            raise LLMError(f"{type(e).__name__}: {e}") from e
        if not text or not text.strip():
            raise LLMError("empty answer")
        return text

    def check(self) -> dict:
        """Fail early if the model is not pulled; return its identity (recorded in the logs)."""
        base = self.url.replace("/api/chat", "")
        tags = requests.get(base + "/api/tags", timeout=10).json()
        models = {m["name"]: m for m in tags.get("models", [])}
        match = models.get(self.model) or models.get(self.model + ":latest")
        if match is None:
            raise RuntimeError(f"Ollama model '{self.model}' is not pulled. Run: ollama pull {self.model}")
        return {"name": match["name"], "digest": match.get("digest"), "modified_at": match.get("modified_at"),
                "details": match.get("details")}
