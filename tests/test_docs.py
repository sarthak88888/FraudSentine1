"""The README makes claims that can be checked statically: commands that must exist, ports that must be published, topics that
must be real, no leftovers of the original project's wrong claims. Measured numbers cannot be checked here: each comes from a run
that the README labels."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _code_blocks(text):
    return "\n".join(re.findall(r"```(?:\w+)?\n(.*?)```", text, re.S))


def test_readme_has_the_required_sections():
    for heading in ("## Architecture", "## Results", "## Quick start", "## What I changed", "## Limitations", "## Tests and CI"):
        assert heading in README, heading
    assert "```mermaid" in README and "flowchart" in README


def test_readme_credits_the_original_project():
    assert "abduldaayim/FraudSentinel" in README and "Extended from" in README
    assert "Sarthak Pundir" in README


def test_readme_has_no_leftovers_of_the_original_wrong_claims():
    for stale in ("<YOUR NAME>", "fraudsentinel123", "zookeeper", "notebooks/", "docker-compose up", "Evidently AI",
                  "auto-retraining triggered"):
        assert stale.lower() not in README.lower(), f"stale claim: {stale}"


def test_relative_links_resolve():
    for target in re.findall(r"\]\((?!https?://|#)([^)]+)\)", README):
        assert (ROOT / target.split("#")[0]).is_file(), f"broken link {target}"


def test_python_modules_in_commands_exist():
    for mod in re.findall(r"python -m ([\w.]+)", _code_blocks(README) + " " + README):
        if mod in ("venv", "pytest", "pip"):
            continue
        assert (ROOT / (mod.replace(".", "/") + ".py")).is_file(), f"README runs python -m {mod}"


def test_make_targets_in_the_readme_exist():
    make = (ROOT / "Makefile").read_text(encoding="utf-8")
    for t in re.findall(r"`make ([\w-]+)`", README):
        assert re.search(rf"^{t}:", make, re.M), f"README mentions make {t}"


def test_producer_flags_in_the_readme_exist():
    source = (ROOT / "src/streaming/producer.py").read_text(encoding="utf-8")
    declared = set(re.findall(r'add_argument\(\s*"(--[\w-]+)"', source))
    cmd = next(ln for ln in README.splitlines() if "src.streaming.producer" in ln)
    used = set(re.findall(r"(--[\w-]+)", cmd)) - {"--profile", "--rm"}
    assert used and used <= declared


def test_every_localhost_port_in_the_readme_is_published_by_compose():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    published = {int(str(p).split(":")[-2]) for s in services.values() for p in s.get("ports", [])}
    ports = {int(p) for p in re.findall(r"localhost:(\d+)", README)}
    assert ports and ports <= published, f"not published: {ports - published}"


def test_kafka_topics_in_the_readme_are_real():
    code = "\n".join(p.read_text(encoding="utf-8") for p in list((ROOT / "src").rglob("*.py")) + [ROOT / "config" / "config.yaml"])
    topics = re.search(r"Topics: (.+?)\.", README).group(1)
    for t in re.findall(r"`(\w+)`", topics):
        assert t in code, f"topic {t} not found in the code or config"


def test_grafana_login_in_the_readme_matches_compose():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "GRAFANA_PASSWORD:-admin" in compose and "`admin` / `admin`" in README


def test_all_docs_exist_and_are_not_stubs():
    for name in ("DECISIONS", "DEPLOYMENT", "INTERVIEW"):
        text = (ROOT / "docs" / f"{name}.md").read_text(encoding="utf-8")
        assert len(text.split()) > 150 and "TODO" not in text, name


def test_interview_questions_are_ten():
    text = (ROOT / "docs" / "INTERVIEW.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^\*\*\d+\. ", text, re.M)) == 10
    assert 4 <= len(re.findall(r"^- ", text.split("## Interview questions")[0], re.M)) <= 5
