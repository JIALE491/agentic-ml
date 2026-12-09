"""The quick check's clone holds exactly the work about to be committed: every
change to the working tree, staged or not, and nothing deleted. On 22 Nov it left out staged
files, so a commit was checked as HEAD had it."""

import subprocess
from pathlib import Path

from agentic_ml.paths import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "clone-work.sh"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def files(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*"))
            if p.is_file() and ".git" not in p.relative_to(root).parts}  # fmt: skip


def test_the_clone_takes_staged_unstaged_new_and_deleted_work(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    for name in ("staged", "unstaged", "both", "undone", "gone-staged", "gone", "kept"):
        (repo / name).write_text("committed\n")
    (repo / "data").mkdir()
    (repo / "data" / "record.json").write_text("committed\n")
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "0")

    (repo / "staged").write_text("staged\n")
    (repo / "both").write_text("staged\n")
    (repo / "undone").write_text("staged\n")
    (repo / "new-staged").write_text("new\n")
    (repo / "data" / "record.json").write_text("staged\n")
    git(repo, "add", "staged", "both", "undone", "new-staged", "data/record.json")
    git(repo, "rm", "-q", "gone-staged")
    (repo / "unstaged").write_text("unstaged\n")
    (repo / "both").write_text("staged, then changed again\n")
    (repo / "undone").write_text("committed\n")  # staged, then put back as committed
    (repo / "new-untracked").write_text("new\n")
    (repo / "gone").unlink()

    clone = tmp_path / "clone"
    done = subprocess.run([str(SCRIPT), str(repo), str(clone)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert files(clone) == files(repo)
    assert not (clone / "gone").exists() and not (clone / "gone-staged").exists()
    assert (clone / "staged").read_text() == "staged\n"  # what the old check left out
    assert (clone / "data" / "record.json").read_text() == "staged\n"
