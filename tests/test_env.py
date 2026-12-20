import pathlib
import re

import ytm

SRC = pathlib.Path(ytm.__file__).parent


def test_environment_is_only_read_through_the_registry():
    # Every variable ytm reads must be in ytm._env, so it shows in the documented table.
    pattern = re.compile(r"os\.environ|os\.getenv|getenv\(")
    offenders = [
        f"{path.relative_to(SRC)}:{n}"
        for path in SRC.rglob("*.py")
        if path.name != "_env.py"
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, f"read the environment through ytm._env instead: {offenders}"


def test_every_listed_variable_is_in_the_docs_table():
    from ytm import _env

    for var in _env.ALL:
        assert var.doc, f"{var.name} has no description"
        assert (f"``{var.name}``" in _env.__doc__) == var.listed, var.name


def test_get_reads_the_environment_at_call_time(monkeypatch):
    from ytm import _env

    monkeypatch.setenv("YTM_CACHE_DIR", "/somewhere")
    assert _env.YTM_CACHE_DIR.get() == "/somewhere"
    monkeypatch.delenv("YTM_CACHE_DIR")
    assert _env.YTM_CACHE_DIR.get("fallback") == "fallback"
