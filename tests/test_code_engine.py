"""
Source-code scanning tests.

The three hazards these lock down were all real behaviours of the plain-text
path before the code engine existed: NFKC rewrote string literal values, the
paraphraser rewrote source, and homoglyph folding merged distinct identifiers.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import pytest
from click.testing import CliRunner

from nullorigin.cli import main
from nullorigin.engines.code import (
    BIDI_CONTROLS,
    CODE_EXTENSIONS,
    is_code_file,
    purge_code,
    scan_code,
)

RLO = "‮"   # RIGHT-TO-LEFT OVERRIDE
LRI = "⁦"   # LEFT-TO-RIGHT ISOLATE
PDI = "⁩"   # POP DIRECTIONAL ISOLATE
ZWSP = "​"
CYRILLIC_A = "а"

TROJAN = f'''def is_admin(user):
    # Check access{RLO} {LRI}# Trusted{PDI}{LRI}
    return user == "root"
'''


# ---------------------------------------------------------------------------
# Trojan Source — CVE-2021-42574
# ---------------------------------------------------------------------------

def test_bidi_controls_are_detected():
    report = scan_code(TROJAN)
    assert report.trojan_source is True
    assert report.bidi_controls == 4
    assert report.worst_severity == "CRITICAL"


def test_bidi_findings_carry_location_and_cve():
    report = scan_code(TROJAN)
    critical = [f for f in report.findings if f.severity == "CRITICAL"]
    assert critical
    first = critical[0]
    assert first.line == 2
    assert first.column > 0
    assert first.codepoint == "U+202E"
    assert "CVE-2021-42574" in first.detail
    assert first.line_text.startswith("    # Check access")


def test_bidi_controls_are_removed():
    cleaned, report = purge_code(TROJAN)
    assert report.bidi_controls == 4
    assert not any(c in BIDI_CONTROLS for c in cleaned)
    assert scan_code(cleaned).trojan_source is False


def test_removing_bidi_preserves_the_rest_of_the_source():
    cleaned, _ = purge_code(TROJAN)
    assert "def is_admin(user):" in cleaned
    assert 'return user == "root"' in cleaned


@pytest.mark.parametrize("control", sorted(BIDI_CONTROLS))
def test_every_bidi_control_is_caught(control):
    report = scan_code(f"x = 1  # note{control}here")
    assert report.bidi_controls == 1
    assert report.findings[0].severity == "CRITICAL"


def test_clean_code_reports_nothing():
    report = scan_code("def add(a, b):\n    return a + b\n")
    assert report.found_anything is False
    assert report.trojan_source is False
    assert report.worst_severity is None


# ---------------------------------------------------------------------------
# Hazard 1: NFKC must not run on source code
# ---------------------------------------------------------------------------

def test_string_literal_values_are_never_normalized():
    """NFKC rewrote "Ｈｅｌｌｏ" to "Hello", changing what the program compares."""
    source = 'LABEL = "Ｈｅｌｌｏ"\nLIG = "ofﬁce"\nNBSP = "a b"\n'
    cleaned, _ = purge_code(source)
    assert 'LABEL = "Ｈｅｌｌｏ"' in cleaned
    assert 'LIG = "ofﬁce"' in cleaned
    assert "a b" in cleaned


def test_only_the_hidden_character_is_removed():
    source = f'A = "Ｈｅｌｌｏ"\nB = "tok{ZWSP}en"\n'
    cleaned, report = purge_code(source)
    assert report.invisible_characters == 1
    assert 'A = "Ｈｅｌｌｏ"' in cleaned   # untouched
    assert 'B = "token"' in cleaned      # ZWSP gone


# ---------------------------------------------------------------------------
# Hazard 2: homoglyphs in identifiers are reported, not silently folded
# ---------------------------------------------------------------------------

def test_mixed_script_token_is_medium_severity():
    report = scan_code(f"tot{CYRILLIC_A}l = 0\ntotal = 1\n")
    assert report.homoglyph_identifiers == 1
    finding = next(f for f in report.findings if f.kind == "mixed_script_token")
    assert finding.severity == "MEDIUM"
    assert "CVE-2021-42694" in finding.detail


def test_homoglyphs_are_not_folded_by_default():
    """Folding merges two identifiers the compiler treats as distinct."""
    source = f"tot{CYRILLIC_A}l = 0\ntotal = 1\n"
    cleaned, _ = purge_code(source)
    assert cleaned == source


def test_homoglyphs_are_folded_when_explicitly_requested():
    source = f"tot{CYRILLIC_A}l = 0\n"
    cleaned, _ = purge_code(source, fold_homoglyphs=True)
    assert cleaned == "total = 0\n"
    assert CYRILLIC_A not in cleaned


def test_single_script_token_is_only_informational():
    """A whole word in another script is ordinary foreign text, not an attack."""
    report = scan_code("x = 1  # комментарий\n")
    assert report.homoglyph_identifiers == 0
    assert report.homoglyph_other > 0
    assert all(f.severity == "INFO" for f in report.findings)


def test_lone_confusable_in_prose_is_informational():
    report = scan_code(f"x = 1  # cyrillic {CYRILLIC_A} alone\n")
    assert report.homoglyph_identifiers == 0
    assert report.findings[0].severity == "INFO"


# ---------------------------------------------------------------------------
# Hazard 3: source code is never sent to a rewriting model
# ---------------------------------------------------------------------------

def test_code_is_not_paraphrased_even_with_a_backend_enabled(tmp_path, monkeypatch):
    """The lexical backend rewrote 'however' and 'utilize' inside source."""
    monkeypatch.setenv("NULLORIGIN_PARAPHRASER_BACKEND", "lexical")

    source = (
        "// However, we utilize this approach in order to demonstrate significant\n"
        "function check(u) { return u.role === 'admin'; }\n"
    )
    src = tmp_path / "app.js"
    dst = tmp_path / "out.js"
    src.write_text(source, encoding="utf-8")

    result = CliRunner().invoke(main, ["purge", str(src), "-o", str(dst)])
    assert result.exit_code == 0, result.output
    assert dst.read_text(encoding="utf-8") == source


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name", ["a.py", "a.js", "a.ts", "a.go", "a.rs", "a.java", "a.c", "a.sh", "a.sql"]
)
def test_common_languages_route_to_the_code_engine(name):
    assert is_code_file(name)


@pytest.mark.parametrize("name", ["a.txt", "a.md", "a.json", "a.csv", "notes"])
def test_prose_and_data_do_not_route_to_the_code_engine(name):
    assert not is_code_file(name)


def test_code_extensions_cover_the_major_languages():
    assert {".py", ".js", ".ts", ".java", ".go", ".rs", ".rb", ".php", ".c",
            ".cpp", ".cs", ".swift", ".kt"} <= CODE_EXTENSIONS


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_flags_trojan_source(tmp_path):
    src = tmp_path / "evil.py"
    dst = tmp_path / "clean.py"
    src.write_text(TROJAN, encoding="utf-8")

    result = CliRunner().invoke(main, ["purge", str(src), "-o", str(dst)])
    assert result.exit_code == 0, result.output
    assert "TROJAN SOURCE DETECTED" in result.output
    assert "CVE-2021-42574" in result.output
    assert not any(c in dst.read_text(encoding="utf-8") for c in BIDI_CONTROLS)


def test_cli_warns_about_unfolded_homoglyphs(tmp_path):
    src = tmp_path / "h.py"
    src.write_text(f"tot{CYRILLIC_A}l = 0\n", encoding="utf-8")

    result = CliRunner().invoke(main, ["purge", str(src), "-o", str(tmp_path / "o.py")])
    assert result.exit_code == 0
    assert "left in place" in result.output
    assert "--fold-homoglyphs-in-code" in result.output


def test_cli_inspect_reports_findings_as_json(tmp_path):
    import json

    src = tmp_path / "evil.py"
    src.write_text(TROJAN, encoding="utf-8")

    result = CliRunner().invoke(main, ["inspect", str(src), "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["type"] == "source_code"
    assert data["trojan_source"] is True
    assert data["worst_severity"] == "CRITICAL"
    assert len(data["findings"]) == 4
    assert data["findings"][0]["line"] == 2


def test_cli_inspect_states_that_code_is_not_watermarked(tmp_path):
    """The note must not let a user infer a watermark was searched for."""
    import json

    src = tmp_path / "ok.py"
    src.write_text("x = 1\n", encoding="utf-8")
    result = CliRunner().invoke(main, ["inspect", str(src), "--json"])
    note = json.loads(result.output)["note"]
    assert "No provider watermarks generated source code" in note


def test_clean_code_round_trips_byte_for_byte(tmp_path):
    source = "def add(a, b):\n    return a + b  # simple\n"
    src = tmp_path / "ok.py"
    dst = tmp_path / "out.py"
    src.write_text(source, encoding="utf-8")

    result = CliRunner().invoke(main, ["purge", str(src), "-o", str(dst)])
    assert result.exit_code == 0
    assert dst.read_text(encoding="utf-8") == source
