# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The documentation against the package: links, commands and every Python block. RUN_SLOW=1 trains as long as the text says."""
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(p for d in (ROOT, ROOT / "docs", ROOT / "leaderboard") for p in (d.glob("*.md") if d == ROOT else d.rglob("*.md")))
NAMES = [p.relative_to(ROOT).as_posix() for p in PAGES]
BLOCK = re.compile(r"^```(\w*)\n(.*?)^```", re.S | re.M)


def _blocks(name, *kinds):
    return [text for kind, text in BLOCK.findall((ROOT / name).read_text(encoding="utf-8")) if kind in kinds]


def _anchors(path):
    text = BLOCK.sub("", path.read_text(encoding="utf-8"))
    heads = re.findall(r"^#+ +(.+?) *$", text, re.M)
    slug = lambda h: re.sub(r"[^\w\- ]", "", re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", h).lower()).replace(" ", "-")          # noqa: E731
    return {slug(h) for h in heads}


@pytest.mark.parametrize("name", NAMES)
def test_links_lead_somewhere(name):
    page, dead = ROOT / name, []
    for target in re.findall(r"\]\(([^)\s]+)\)", BLOCK.sub("", page.read_text(encoding="utf-8"))):
        if re.match(r"[a-z]+:", target):
            continue
        file, _, anchor = target.partition("#")
        path = (page.parent / file).resolve() if file else page
        if not path.exists() or (anchor and path.suffix == ".md" and anchor not in _anchors(path)):
            dead.append(target)
    assert not dead


@pytest.mark.parametrize("name", NAMES)
def test_headings_skip_no_level(name):
    levels = [len(h) for h in re.findall(r"^(#+) ", BLOCK.sub("", (ROOT / name).read_text(encoding="utf-8")), re.M)]
    assert levels[:1] == [1] and all(b <= a + 1 for a, b in zip(levels, levels[1:]))


def test_every_data_file_has_a_row_with_its_licence():
    text = (ROOT / "DATA_LICENSES.md").read_text(encoding="utf-8")
    rows = [n for line in text.splitlines() if line.startswith("|") for n in re.findall(r"`([^`]+/[^`]+)`", line.split("|")[1])]
    found = {p.relative_to(ROOT).as_posix() for d in ("physical_gym", "docs", "leaderboard", "tests") for p in (ROOT / d).rglob("*") if p.suffix in (".json", ".npz", ".csv", ".gif")}
    inside = lambda name: name in rows or any(r.endswith("/") and name.startswith(r) for r in rows)          # noqa: E731
    assert not sorted(n for n in found if not inside(n))
    assert not [r for r in rows if not (ROOT / r).exists()]
    assert len(rows) == len(set(rows))


def test_names_of_environments_agree():
    """README in both languages, the registry, the evaluation set and the tables of the leaderboard use the same names."""
    show = """import physical_gym as pg
for n, d in pg.registered().items():
    if d.kwargs.get("role") != "twin" and not d.description.startswith("earlier name"): print(n)"""          # a new process: tests register environments of their own
    done = subprocess.run([sys.executable, "-c", show], cwd=ROOT, capture_output=True, text=True, check=True, env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)})
    names = set(done.stdout.split())
    rows = [[line for line in (ROOT / f).read_text(encoding="utf-8").splitlines() if re.match(r"\| `[A-Za-z0-9-]+-v\d+`", line)] for f in ("README.md", "README.zh.md")]
    tables = [set(re.findall(r"`([A-Za-z0-9-]+-v\d+)`", " ".join(r))) for r in rows]
    assert tables[0] == tables[1] == names
    scored = set(json.loads((ROOT / "leaderboard/evaluation_set.json").read_text())["instances"])
    assert scored <= names
    for f in ("planned_rows.json", "registered_rows.json"):
        if (ROOT / "leaderboard" / f).exists():
            assert {r["env"] for r in json.loads((ROOT / "leaderboard" / f).read_text())["rows"]} <= scored


def _commands():
    found = set()
    for name in NAMES:
        for line in "\n".join(_blocks(name, "bash", "")).replace("\\\n", " ").splitlines():
            for part in line.split("&&"):
                words = shlex.split(part, comments=True) if part.strip().startswith("python ") else []
                if words and "path/to/" not in part and not words[1:3] == ["-m", "pip"] and not words[1:3] == ["-m", "pytest"]:
                    n = 3 if words[1] == "-m" else 2
                    found.add((tuple(words[1:n]), tuple(sorted({w for w in words[n:] if w.startswith("--")}))))
    return sorted(found)


@pytest.mark.parametrize("program,flags", _commands(), ids=lambda x: " ".join(x))
def test_commands_exist_with_their_options(program, flags):
    file = ROOT / (program[1].replace(".", "/") if program[0] == "-m" else program[0])
    assert file.exists() or file.with_suffix(".py").exists()
    if flags:
        done = subprocess.run([sys.executable, *program, "--help"], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)})
        missing = [f for f in flags if f not in done.stdout]
        assert done.returncode == 0 and not missing, done.stdout + done.stderr


ROLLOUT = {"docs/envs/loon_balloon.md": 196_608}      # plant steps of one update with the settings of that environment


def _short(code, steps):
    """The same calls with small budgets."""
    cap = lambda key, most: lambda m: f"{key}={min(int(m[1].replace('_', '')), most)}"             # noqa: E731
    for key, most in (("steps", steps), ("episodes", 8), ("seeds", 2), ("num_envs", 64)):
        code = re.sub(rf"\b{key}=(\d[\d_]*)", cap(key, most), code)
    return code


@pytest.mark.parametrize("name", [n for n in NAMES if _blocks(n, "python")])
def test_python_blocks_run_as_written(name, monkeypatch, tmp_path, temporary_registrations, request):
    """In one session per page, from top to bottom. A block with ``__name__`` belongs into a module of the reader and is only compiled."""
    monkeypatch.chdir(tmp_path)
    session = {"__name__": "session"}
    for i, code in enumerate(_blocks(name, "python")):
        program = compile(code if os.environ.get("RUN_SLOW") else _short(code, ROLLOUT.get(name, 16_384)), f"{name} block {i + 1}", "exec")
        if "gymnasium" in code:
            request.getfixturevalue("gym_registrations")
        if "__name__" not in code:
            exec(program, session)
