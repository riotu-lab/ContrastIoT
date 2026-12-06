"""Unit tests of the LLM answer parser (seconds, no dataset, no LLM).

    python -m pytest tests -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contrastiot.llm import parse_answer, parse_response, parse_response_strict  # noqa: E402


def test_clean_answer_unchanged():
    t = 'Answer:\n{"attack_type": "DDoS", "confidence": 0.95, "reasoning": "Flow Duration is high"}'
    assert parse_response(t) == parse_response_strict(t)
    assert parse_answer(t) == ("DDoS", 0.95, "Flow Duration is high")


def test_escaped_underscores_recovered():
    t = ('{"attack_type": "ARP\\_poisoning", "confidence": 1.0, '
         '"reasoning": "flow\\_duration is 0.0 and fwd\\_pkts\\_tot has a value of 2.0"}')
    assert parse_response_strict(t) == {}                 # a strict JSON parser loses this answer
    lab, conf, reas = parse_answer(t)
    assert lab == "ARP_poisioning"                        # escape removed, then the RT-IoT22 alias
    assert conf == 1.0
    assert reas == "flow_duration is 0.0 and fwd_pkts_tot has a value of 2.0"


def test_other_illegal_escape_kept_as_backslash():
    t = '{"attack_type": "Spoofing", "confidence": 0.9, "reasoning": "Heart\\_rate \\% drop"}'
    lab, conf, reas = parse_answer(t)
    assert (lab, conf) == ("Spoofing", 0.9)
    assert reas == "Heart_rate \\% drop"


def test_invalid_json_still_empty():
    assert parse_response('{"attack_type": "DDoS", "confidence": }') == {}
    assert parse_response("no json here") == {}
    assert parse_answer("") == (None, 0.0, "")


def test_alias_with_spaces():
    assert parse_answer('{"attack_type": " ARP_poisoning ", "confidence": 0.8}')[0] == "ARP_poisioning"


# ------------------------------------------------------------------ label matching (canonical_label)
from contrastiot.llm import canonical_label  # noqa: E402

RT = ["ARP_poisioning", "BENIGN", "DDOS_Slowloris", "DOS_SYN_Hping", "Metasploit_Brute_Force_SSH", "NMAP_FIN_SCAN",
      "NMAP_OS_DETECTION", "NMAP_TCP_scan", "NMAP_UDP_SCAN", "NMAP_XMAS_TREE_SCAN"]
CIC = ["BENIGN", "Botnet", "DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS Slowloris", "FTP-Patator",
       "Heartbleed", "Infiltration", "Infiltration - Portscan", "Portscan", "SSH-Patator", "Web Attack - Brute Force",
       "Web Attack - SQL Injection", "Web Attack - XSS"]
WUSTL = ["Data Alteration", "Spoofing", "normal"]


def test_rtiot_arp_variants():
    for v in ("ARP_poisoning", "ARP_poisioning", "arp_poisoning", "ARP Poisoning", "ARP-poisoning",
              " ARP_poisoning ", "ARP_Poisonning"):
        assert canonical_label(v, RT) == "ARP_poisioning", v


def test_case_spacing_punctuation():
    assert canonical_label("nmap_tcp_scan", RT) == "NMAP_TCP_scan"
    assert canonical_label("NMAP TCP SCAN", RT) == "NMAP_TCP_scan"
    assert canonical_label("Benign", CIC) == "BENIGN"
    assert canonical_label("DoS-Hulk", CIC) == "DoS Hulk"
    assert canonical_label("Web Attack – SQL Injection", CIC) == "Web Attack - SQL Injection"
    assert canonical_label("WebAttack-XSS", CIC) == "Web Attack - XSS"
    assert canonical_label("Normal", WUSTL) == "normal"
    assert canonical_label("data alteration", WUSTL) == "Data Alteration"


def test_similar_classes_not_confused():
    assert canonical_label("Infiltration", CIC) == "Infiltration"
    assert canonical_label("Infiltration Portscan", CIC) == "Infiltration - Portscan"
    assert canonical_label("Portscan", CIC) == "Portscan"
    assert canonical_label("DoS Slowloris", CIC) == "DoS Slowloris"
    assert canonical_label("DDOS_Slowloris", RT) == "DDOS_Slowloris"


def test_unknown_or_ambiguous_labels_unchanged():
    assert canonical_label("DoS", CIC) == "DoS"                   # ambiguous: never forced onto a class
    assert canonical_label("Ransomware", CIC) == "Ransomware"
    assert canonical_label("", CIC) == ""
    assert canonical_label(None, CIC) is None


def test_parse_answer_with_classes():
    t = '{"attack_type": "nmap\\_os\\_detection", "confidence": 0.95, "reasoning": "x"}'
    assert parse_answer(t, RT)[0] == "NMAP_OS_DETECTION"
    assert parse_answer(t)[0] == "nmap_os_detection"              # without classes: aliases only
