"""Run the board in disposable repositories without touching the actual board."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", repo, "-c", "user.name=Board Test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", *args], text=True,
    )


class BoardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.main = self.root / "main checkout"
        self.main.mkdir()
        git(self.main, "init", "-q", "-b", "main")
        self.script = self.main / "tools/worktrees.py"
        self.script.parent.mkdir()
        shutil.copyfile(Path(__file__).parents[1] / "tools/worktrees.py", self.script)
        (self.main / "common file").write_text("baseline")
        git(self.main, "add", ".")
        git(self.main, "commit", "-qm", "base")
        self.issue = self.root / "issue 42"
        git(self.main, "worktree", "add", "-q", "-b", "codex/issue-42-demo", self.issue)
        self.state = self.main / ".git/lama-worktrees.json"

    def board(self, *args, cwd=None, ok=True):
        result = subprocess.run([sys.executable, self.script, *args], cwd=cwd or self.issue,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0 if ok else 2, result.stderr)
        return result.stdout if ok else result.stderr

    def test_inventory_committed_open_and_escaped(self):
        (self.issue / "common file").write_text("work")
        git(self.issue, "commit", "-qam", "new")
        (self.main / "common file").write_text("local")
        (self.issue / "<script>alert(1)").touch()
        (self.issue / "new\nfile").touch()
        git(self.issue, "add", "new\nfile")
        before = (self.main / ".git/index").read_bytes()
        text = self.board()
        self.assertIn("#42", text)
        self.assertIn("2 offen · 1 im Branch", text)
        self.assertIn("common file  main checkout (offen) · issue 42 (Commit)", text)
        html = self.board("--html")
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;alert(1)", html)
        self.assertIn("<tr><td>common file</td>", html)
        self.assertIn('<td class="active">offen</td>', html)
        self.assertIn('<td class="">Commit</td>', html)
        self.assertEqual((self.main / ".git/index").read_bytes(), before)
        self.assertFalse(self.state.exists())

    def test_clone_duplicate_issue_and_release(self):
        other = self.root / "independent"
        git(self.main, "clone", "-q", self.main, other)
        git(other, "switch", "-qc", "experiment")
        args = ["claim", "42", "--owner", "alpha", "--task", "Debug", "--files", "common file"]
        self.assertIn("passen nicht", self.board("claim", "77", *args[2:], ok=False))
        self.board(*args)
        self.assertIn("#42  experiment", self.board("register", "42", "--path", other))
        self.assertIn("Issue bereits belegt", self.board(*args, cwd=other, ok=False))
        self.assertIn("anderen Agenten", self.board("release", "--owner", "beta", ok=False))
        self.board("release", "--owner", "alpha")
        (self.main / "common file").write_text("local")
        self.assertIn("independent (geplant)", self.board(*args, cwd=other))
        self.assertIn("Zuständigkeit", self.board("unregister", "--path", other, ok=False))
        other.rename(self.root / "moved")
        self.assertIn("Prüfen", self.board(cwd=self.main))
        self.board("release", "--owner", "alpha", "--path", other)
        self.assertNotIn("independent", self.board("unregister", "--path", other))

    def test_two_writers_and_detached(self):
        def claim(owner):
            return subprocess.run([sys.executable, self.script, "claim", "42", "--owner", owner,
                                   "--task", "A", "--files", "x"], cwd=self.issue, capture_output=True)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(claim, ["one", "two"]))
        self.assertEqual(sorted(r.returncode for r in results), [0, 2])
        git(self.issue, "switch", "-q", "--detach")
        text = self.board()
        self.assertIn("alte Zuordnung", text)
        self.assertIn("detached", text)
        self.assertIn("Issue-Branch", self.board("claim", "42", "--owner", "x", "--task",
                                                "A", "--files", "x", ok=False))
        shutil.rmtree(self.issue)
        self.assertIn("Prüfen", self.board(cwd=self.main))
        self.assertIn("prunable", git(self.main, "worktree", "list", "--porcelain"))

    def test_registration_tracks_branch_and_protects_linked_claims(self):
        other = self.root / "clone"
        linked = self.root / "extra"
        git(self.main, "clone", "-q", self.main, other)
        git(other, "switch", "-qc", "experiment")
        git(other, "worktree", "add", "-qb", "codex/issue-88-remote", linked)
        self.board("register", "70", "--path", other)
        self.board("claim", "88", "--owner", "alpha", "--task", "run", "--files", "x", cwd=linked)
        self.assertIn("Zuständigkeit", self.board("unregister", "--path", other, ok=False))
        git(other, "switch", "-qc", "different")
        self.assertIn("Registrierung prüfen", self.board())
        self.assertIn("Registrierung", self.board("claim", "70", "--owner", "beta",
                                                 "--task", "run", "--files", "x", cwd=other, ok=False))
        self.board("release", "--owner", "alpha", cwd=linked)
        self.assertNotIn("different", self.board("unregister", "--path", other))
