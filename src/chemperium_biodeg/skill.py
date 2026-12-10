"""Install the agent skill that ships with the package.

The skill is one ``SKILL.md`` file. Claude Code, Codex and Antigravity read the same format, each from its own
folder; :func:`install` copies the file there.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Iterable, List, Optional

SKILL_NAME = "chemperium-biodeg"

# agent -> (folder under the home directory, folder under a project directory)
AGENT_DIRS = {
    "claude": (".claude/skills", ".claude/skills"),
    "codex": (".agents/skills", ".agents/skills"),
    "antigravity": (".gemini/config/skills", ".agents/skills"),
}


def skill_text() -> str:
    """The text of the ``SKILL.md`` shipped with this version."""
    return resources.files("chemperium_biodeg").joinpath("data/skill/SKILL.md").read_text(encoding="utf-8")


def install(agents: Optional[Iterable[str]] = None, project: Optional[Path] = None) -> List[Path]:
    """Write the skill into the skill folders of ``agents`` (default: all) and return the files written.

    Args:
        agents: Any of ``"claude"``, ``"codex"`` and ``"antigravity"``.
        project: A project directory. Default: the user's home directory, so that the skill is
            available in every project.
    """
    agents = list(agents or AGENT_DIRS)
    unknown = [a for a in agents if a not in AGENT_DIRS]
    if unknown:
        raise ValueError(f"unknown agent(s) {unknown}; choose from {sorted(AGENT_DIRS)}")
    root = Path(project) if project is not None else Path.home()
    text = skill_text()
    written: List[Path] = []
    for agent in agents:
        path = root / AGENT_DIRS[agent][0 if project is None else 1] / SKILL_NAME / "SKILL.md"
        if path in written:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written
