"""Static checks of the CI workflow and the Makefile: the wiring that breaks silently (a renamed module, a flag that no
longer exists, a destructive default). They do not run the workflow; that needs GitHub."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MAKE = (ROOT / "Makefile").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def steps():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    return wf["jobs"]["test"]["steps"]


def _runs(steps):
    return [s["run"] for s in steps if "run" in s]


def _targets():
    """{target: [recipe lines]} from the Makefile."""
    out, cur = {}, None
    for line in MAKE.splitlines():
        m = re.match(r"^([A-Za-z0-9_-]+):(?!=)", line)
        if m:
            cur = m.group(1)
            out[cur] = []
        elif line.startswith("\t") and cur:
            out[cur].append(line.strip())
    return out


def test_workflow_uses_python_311_and_checks_out_the_code(steps):
    py = next(s for s in steps if str(s.get("uses", "")).startswith("actions/setup-python"))
    assert str(py["with"]["python-version"]) == "3.11"
    assert any(str(s.get("uses", "")).startswith("actions/checkout") for s in steps)


def test_workflow_lint_rules_match_the_makefile(steps):
    rules = re.search(r"^RUFF_RULES = (.+)$", MAKE, re.M).group(1)
    lint = next(r for r in _runs(steps) if r.startswith("ruff check"))
    assert rules in lint and lint.endswith("src tests scripts")


def test_workflow_installs_requirements_without_notebook_packages_and_pins_ruff(steps):
    install = next(r for r in _runs(steps) if "pip install" in r)
    assert "jupyter" in install and "grep -v" in install and "requirements-ci.txt" in install
    assert re.search(r"ruff==\d+\.\d+\.\d+", install) and "setuptools<81" in install


def test_workflow_runs_suite_then_the_smoke_test_and_both_exist(steps):
    runs = _runs(steps)
    suite = next(r for r in runs if "pytest" in r and "--ignore" in r)
    smoke = next(r for r in runs if "pytest" in r and "--ignore" not in r)
    ignored = re.search(r"--ignore=(\S+)", suite).group(1)
    assert ignored == re.search(r"pytest -q (\S+)", smoke).group(1)
    assert (ROOT / ignored).is_file()


def test_workflow_validates_the_compose_file(steps):
    assert any(r.startswith("docker compose config") for r in _runs(steps))


def test_every_phony_target_has_a_recipe_and_help_lists_it():
    phony = set(re.search(r"^\.PHONY:(.+)$", MAKE, re.M).group(1).split())
    targets = _targets()
    assert phony == set(targets)
    for t in phony - {"help"}:
        assert targets[t], f"target {t} has no recipe"
        assert f"make {t}" in "\n".join(targets["help"]) or t in ("infra-down", "down", "logs"), f"help does not mention {t}"


def test_every_python_module_in_the_makefile_exists():
    for mod in re.findall(r"\$\(PY\) -m ([\w.]+)", MAKE):
        if mod in ("pytest", "pip", "uvicorn"):
            continue
        assert (ROOT / (mod.replace(".", "/") + ".py")).is_file(), f"make runs python -m {mod}, which does not exist"


@pytest.mark.parametrize("module,target", [("src/streaming/producer.py", "stream"), ("scripts/drift_demo.py", "demo")])
def test_cli_flags_in_the_makefile_exist_in_the_program(module, target):
    source = (ROOT / module).read_text(encoding="utf-8")
    declared = set(re.findall(r'add_argument\(\s*"(--[\w-]+)"', source))
    used = set(re.findall(r"(--[\w-]+)", " ".join(_targets()[target])))
    assert used and used <= declared, f"make {target} uses undeclared flags {used - declared}"


def test_compose_commands_use_v2_syntax_and_existing_files():
    assert "docker-compose " not in MAKE.replace("docker-compose.infra.yml", "").replace("docker-compose.yml", "")
    for name in re.findall(r"-f (\S+\.ya?ml)", MAKE):
        assert (ROOT / name).is_file()


def test_only_reset_deletes_volumes_and_clean_never_touches_user_data():
    targets = _targets()
    for name, lines in targets.items():
        if name != "reset":
            assert not any(re.search(r"\bdown\b.*\s-v\b", ln) for ln in lines), f"make {name} deletes volumes"
    clean = " ".join(targets["clean"])
    for protected in ("reports", "models", "data", "mlflow", ".venv"):
        assert protected not in clean.replace("./.venv/*", ""), f"make clean mentions {protected}"
    assert "rm -rf" in clean and "-name" in clean


def test_deployment_notes_state_what_was_not_tested():
    text = (ROOT / "docs" / "DEPLOYMENT.md").read_text(encoding="utf-8")
    assert "Not deployed" in text and "Not possible as designed" in text


def test_license_names_the_author_and_has_no_placeholder():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "<YOUR NAME>" not in text and "Sarthak Pundir" in text and "abduldaayim" in text
