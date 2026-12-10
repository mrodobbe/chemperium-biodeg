"""The agent skill ships with the package and is copied to each agent's folder."""
from pathlib import Path

from chemperium_biodeg import skill
from chemperium_biodeg.cli import main


def test_skill_has_frontmatter():
    text = skill.skill_text()
    assert text.startswith("---\nname: chemperium-biodeg\ndescription: ")


def test_install_for_user(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    written = skill.install()
    assert [p.relative_to(tmp_path).as_posix() for p in written] == [
        ".claude/skills/chemperium-biodeg/SKILL.md",
        ".agents/skills/chemperium-biodeg/SKILL.md",
        ".gemini/config/skills/chemperium-biodeg/SKILL.md",
    ]
    assert all(p.read_text(encoding="utf-8") == skill.skill_text() for p in written)


def test_install_for_project_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["skill", "--project"]) == 0
    assert (tmp_path / ".claude/skills/chemperium-biodeg/SKILL.md").is_file()
    assert (tmp_path / ".agents/skills/chemperium-biodeg/SKILL.md").is_file()
    assert capsys.readouterr().out.count("SKILL.md") == 2  # Codex and Antigravity share a project folder


def test_install_one_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert main(["skill", "--agent", "codex"]) == 0
    assert (tmp_path / ".agents/skills/chemperium-biodeg/SKILL.md").is_file()
    assert not (tmp_path / ".claude").exists()
