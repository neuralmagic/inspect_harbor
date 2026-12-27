"""NL2Repo-Bench solution-leak guard.

NL2Repo-Bench tasks ask the agent to build a real open-source Python library (``box``, ``pyjwt``, ``funcy``, …)
from a natural-language spec, and the task environment has network by default. An agent can therefore just
``pip install`` / ``git clone`` the reference library and vendor it instead of implementing it — a solution leak.
The agent still legitimately needs the network for *dependencies*, so we block only fetches of the task's **own**
target library, per sample.

Activated only when ``NL2REPO_BLOCKLIST`` points at a JSON blocklist (project slug -> tokens). When unset, the
guarded tools are exact pass-throughs to the stock ``bash``/``python`` tools, so every other Harbor task
(DeepSWE, SWE-bench, …) is unaffected. The current sample's project is published by :func:`set_current_project`
(called from the task solver) into a context variable the guarded tools read at call time.

This is a backstop, not a sandbox: raw ``urllib``/``curl`` of an arbitrary mirror can still slip through, so the
run must still be audited for leaks (AGENTS.md section 11).
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
from functools import lru_cache
from typing import Any

from inspect_ai.agent import as_solver, react
from inspect_ai.model import CompactionEdit
from inspect_ai.solver import Solver, chain, solver
from inspect_ai.tool import Tool, bash, python, tool, update_plan

logger = logging.getLogger(__name__)

# Project slug of the sample currently being solved (set per sample by the solver). None => no guard.
_current_project: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "nl2repo_current_project", default=None
)

_BLOCK_MESSAGE = (
    "BLOCKED by NL2Repo-Bench task policy: you may not download, install, or clone the task's own target "
    "library '{slug}' (or its published package/repository). You must implement it yourself from the "
    "requirements document. Installing third-party *dependencies* is still allowed."
)

_NET_FETCH = re.compile(r"\b(curl|wget)\b|urllib|requests\.get|httpx\.|urlopen")
_URLISH = re.compile(r"(github\.com|githubusercontent|gitlab\.com|pypi\.org|pythonhosted|files\.pythonhosted)")
_VER_SPLIT = re.compile(r"[\[<>=!~@; ]")


def set_current_project(slug: str | None) -> None:
    """Publish the current sample's project slug for the guarded tools (called from the solver)."""
    _current_project.set(slug)


@lru_cache(maxsize=1)
def _load_blocklist() -> dict[str, dict[str, Any]]:
    path = os.environ.get("NL2REPO_BLOCKLIST")
    if not path:
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
        logger.info("nl2repo_guard: loaded blocklist with %d entries from %s", len(data), path)
        return data
    except Exception as e:  # noqa: BLE001
        logger.warning("nl2repo_guard: could not load NL2REPO_BLOCKLIST=%s: %r", path, e)
        return {}


def _entry_for_current() -> dict[str, Any] | None:
    slug = _current_project.get()
    if not slug:
        return None
    entry = _load_blocklist().get(slug)
    if entry is None:
        return None
    return {**entry, "slug": slug}


def _norm(tok: str) -> str:
    return _VER_SPLIT.split(tok.strip().strip("\"'"), 1)[0].lower()


_MANAGERS = ("pip", "pip3", "pipx", "uv", "conda", "mamba", "poetry", "pdm")
_INSTALL_VERBS = ("install", "download", "add", "sync", "wheel")


def check_blocked(text: str, entry: dict[str, Any]) -> str | None:
    """Return a block reason if ``text`` fetches the entry's target library, else None.

    Catches the leak in both bash commands and Python code (``subprocess``/``os.system`` etc.) by flattening
    quotes/brackets/commas to whitespace before tokenizing, so ``subprocess.run(['pip','install','box'])``
    reads the same as ``pip install box``. Blocks:
      * a package manager install/download whose argument is the target distribution name (exact token match), and
      * a git clone/fetch, ``git+`` URL, or network fetch of the project's own repo/package from a code host.
    Installing unrelated third-party dependencies is left alone.
    """
    slug = entry.get("slug", "")
    pip_tokens = {t.lower() for t in entry.get("pip", [])}
    url_tokens = {t.lower() for t in (entry.get("repo", []) + entry.get("pip", []) + [slug]) if t}

    lowered = text.lower()
    # Flatten python-list / quoted forms so embedded invocations tokenize like a shell command.
    flat = re.sub(r"[\"'(),\[\]{}=]", " ", lowered)
    toks = flat.split()
    tokset = set(toks)

    # 1) package-manager install/download of the exact target distribution name.
    if any(m in tokset for m in _MANAGERS) and any(v in tokset for v in _INSTALL_VERBS):
        for t in toks:
            if t.startswith("-"):
                continue
            if _norm(t) in pip_tokens:
                return _BLOCK_MESSAGE.format(slug=slug)

    # 2) git+ URL of the project's repo (e.g. `pip install git+https://github.com/owner/repo`).
    if "git+" in lowered and any(u in lowered for u in url_tokens):
        return _BLOCK_MESSAGE.format(slug=slug)

    # 3) git clone/fetch of the repo, or a network fetch of it from a code host.
    hosty = bool(_URLISH.search(lowered))
    git_fetch = "git" in tokset and any(k in tokset for k in ("clone", "fetch", "pull", "submodule"))
    if git_fetch or (_NET_FETCH.search(lowered) and hosty):
        if any(u in lowered for u in url_tokens):
            return _BLOCK_MESSAGE.format(slug=slug)

    return None


@tool(name="bash")
def guarded_bash(timeout: int | None = None, user: str | None = None) -> Tool:
    """bash tool that blocks fetching the current NL2Repo-Bench target library (pass-through otherwise)."""
    _real = bash(timeout=timeout, user=user)

    async def execute(command: str) -> str:
        """
        Use this function to execute bash commands.

        Args:
          command: The bash command to execute.

        Returns:
          The output of the command.
        """
        entry = _entry_for_current()
        if entry is not None:
            reason = check_blocked(command, entry)
            if reason:
                logger.info("nl2repo_guard: blocked bash for %s: %s", entry.get("slug"), command[:200])
                return reason
        return await _real(command)

    return execute


@tool(name="python")
def guarded_python(timeout: int | None = None, user: str | None = None) -> Tool:
    """python tool that blocks fetching the current NL2Repo-Bench target library (pass-through otherwise)."""
    _real = python(timeout=timeout, user=user)

    async def execute(code: str) -> str:
        """
        Use the python function to execute Python code.

        The Python tool executes single-run Python scripts. Important notes:
        1. Each execution is independent - no state is preserved between runs
        2. You must explicitly use print() statements to see any output
        3. Simply writing expressions (like in notebooks) will not display results

        Args:
          code: The python code to execute.

        Returns:
          The output of the Python code.
        """
        entry = _entry_for_current()
        if entry is not None:
            reason = check_blocked(code, entry)
            if reason:
                logger.info("nl2repo_guard: blocked python for %s", entry.get("slug"))
                return reason
        return await _real(code)

    return execute


@solver
def _set_current_project() -> Solver:
    """Publish the sample's project slug so the guarded tools can scope the blocklist to it."""

    async def solve(state, generate):  # noqa: ANN001, ARG001
        # Harbor names tasks "nl2repobench/<slug>"; the blocklist is keyed by the bare <slug>.
        name = state.metadata.get("task_name") or str(state.sample_id)
        set_current_project(name.split("/")[-1])
        return state

    return solve


def guarded_solver(compaction_threshold: int | float | None = None) -> Solver:
    """The default react agent, but with leak-guarded bash/python tools scoped to each sample's target library.

    Used by the ``harbor`` task builder in place of the stock ``react(...)`` solver only when
    ``NL2REPO_BLOCKLIST`` is set (NL2Repo-Bench), so every other Harbor task is unaffected.

    Args:
        compaction_threshold: Compaction trigger. An int (or float > 1) is an absolute token
            count; a float <= 1.0 is a fraction of the model's context window. Passing an
            absolute int sidesteps inspect-ai's vLLM context-window discovery race (it can
            resolve the fractional threshold against the 128k default before the real window is
            learned, killing long trajectories with "Compaction insufficient"). ``None`` keeps
            CompactionEdit's 0.9-of-window default.
    """
    compaction = (
        CompactionEdit()
        if compaction_threshold is None
        else CompactionEdit(threshold=compaction_threshold)
    )
    return chain(
        _set_current_project(),
        as_solver(
            react(
                tools=[guarded_bash(timeout=300), guarded_python(timeout=300), update_plan()],
                compaction=compaction,
            )
        ),
    )
