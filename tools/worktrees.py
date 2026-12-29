#!/usr/bin/env python3
"""Local issue board. The default view is read-only."""
import argparse
from collections import defaultdict
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(path, *args):
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
                "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        env.pop(key, None)
    env["GIT_NO_LAZY_FETCH"] = "1"
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", path, *args], capture_output=True,
        env=env,
    )
    if result.returncode:
        raise ValueError(f"{path} · {os.fsdecode(result.stderr).strip() or args[0]}")
    return os.fsdecode(result.stdout).removesuffix("\n")


def checkout(path):
    return git(path, "rev-parse", "--show-toplevel")


def worktrees(root):
    for block in git(root, "worktree", "list", "--porcelain", "-z").split("\0\0"):
        if block:
            yield dict(item.partition(" ")[::2] for item in block.split("\0") if item)


def issues(branch):
    return re.findall(r"(?:#|\bissue-)(\d+)\b", branch)


def changes(path, head):
    lines = git(path, "status", "--porcelain=v1", "--no-renames", "-zuall")
    dirty = {line[3:] for line in lines.split("\0") if line}
    for ref in ("refs/heads/main", "refs/remotes/origin/main"):
        try:
            base = git(path, "merge-base", ref, head)
        except ValueError:
            continue
        diff = git(path, "diff", "--no-renames", "--name-only", "-z", base, head, "--")
        return dirty, set(filter(None, diff.split("\0"))), ref.removeprefix("refs/heads/").removeprefix("refs/remotes/")
    return dirty, set(), "Basis fehlt"


def inventory(state):
    seen = set()
    for root in [str(ROOT), *state["clones"]]:
        try:
            if checkout(root) != root:
                raise ValueError(f"Kein Checkout unter {root}")
            entries = list(worktrees(root))
        except ValueError as exc:
            seen.add(root)
            yield {"path": root, "error": str(exc), "claim": state["claims"].get(root, {})}
            continue
        for item in entries:
            path = item["worktree"]
            if path in seen:
                continue
            seen.add(path)
            branch = item.get("branch", "").removeprefix("refs/heads/")
            head = item.get("HEAD", "")
            flags = [key for key in ("locked", "prunable", "bare", "detached") if key in item]
            if path.startswith(("/tmp/", "/var/tmp/", "/dev/shm/", "/run/")):
                flags.append("temporärer Pfad")
            row = dict(path=path, branch=branch or "detached", head=head[:8], flags=flags)
            claim = state["claims"].get(path)
            if claim and claim["branch"] != branch:
                flags.append(f"alte Zuordnung · {claim['owner']} auf {claim['branch']}")
            elif claim:
                row["claim"] = claim
            ids = issues(branch)
            registered = state["clones"].get(path)
            if registered:
                if registered["branch"] == branch:
                    ids = ids or [registered["issue"]]
                else:
                    flags.append("Registrierung prüfen · zuvor " + registered["branch"])
            row["issues"] = ids or ([row["claim"]["issue"]] if row.get("claim") else [])
            try:
                if "prunable" in item or checkout(path) != path:
                    raise ValueError("Checkout fehlt oder ist verschoben")
                dirty, committed, base = changes(path, head)
                if base == "Basis fehlt":
                    flags.append(base)
                row.update(dirty=dirty, committed=committed, base=base)
            except ValueError as exc:
                row["error"] = str(exc)
            yield row
    for path in state["claims"].keys() - seen:
        yield dict(path=path, error="Verwaiste Zuständigkeit · " + state["claims"][path]["owner"])


def overlaps(rows):
    by_file = defaultdict(list)
    for row in rows:
        sources = {"offen": row.get("dirty", set()), "Commit": row.get("committed", set()),
                   "geplant": set(row.get("claim", {}).get("files", []))}
        for name in set().union(*sources.values()):
            labels = [key for key, files in sources.items() if name in files]
            by_file[name].append((row["path"], "+".join(labels)))
    return {name: entries for name, entries in sorted(by_file.items()) if len(entries) > 1}


def update(file, args):
    import fcntl  # Advisory lock shared by all agents using this board on Linux.

    with file.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(file)
        path = str(Path(args.path).resolve())
        if args.action != "unregister" and not (args.action == "release" and path in state["claims"]):
            path = checkout(args.path)
        if args.action == "unregister":
            if path not in state["clones"]:
                raise ValueError("Kein Zusatzklon an diesem Pfad registriert.")
            related = {path}
            if Path(path).exists():
                related.update(item["worktree"] for item in worktrees(path))
            if related.intersection(state["claims"]):
                raise ValueError("Zuerst die Zuständigkeit freigeben.")
            del state["clones"][path]
        elif args.action == "register":
            if Path(args.path).resolve() != Path(path):
                raise ValueError("Bitte den Checkout-Root angeben.")
            branch = git(path, "branch", "--show-current")
            if not branch or branch == "main" or (issues(branch) and args.issue not in issues(branch)):
                raise ValueError("Issue und Branch passen nicht zusammen.")
            if path in state["clones"] and state["clones"][path] != dict(issue=args.issue, branch=branch):
                raise ValueError("Bereits registriert. Erst Zuordnung klären und abmelden.")
            if git(path, "rev-parse", "--path-format=absolute", "--git-common-dir") == str(file.parent):
                raise ValueError("Eigene Worktrees werden automatisch erkannt.")
            state["clones"][path] = dict(issue=args.issue, branch=branch)
        elif args.action == "release":
            claim = state["claims"].get(path)
            if not claim or claim["owner"] != args.owner:
                raise ValueError("Zuständigkeit fehlt oder gehört einem anderen Agenten.")
            del state["claims"][path]
        else:
            rows = list(inventory(state))
            row = next((r for r in rows if r["path"] == path and "branch" in r), None)
            if not row or "error" in row or row["branch"] in ("main", "detached"):
                raise ValueError("Registrierten, erreichbaren Issue-Branch verwenden.")
            if path in state["clones"] and state["clones"][path]["branch"] != row["branch"]:
                raise ValueError("Registrierung für diesen Branch aktualisieren.")
            if row["issues"] and args.issue not in row["issues"]:
                raise ValueError("Issue und Branch passen nicht zusammen.")
            if path in state["claims"]:
                raise ValueError("Checkout bereits belegt. Zuerst Übergabe klären.")
            for other, claim in state["claims"].items():
                if claim["issue"] == args.issue:
                    raise ValueError(f"Issue bereits belegt in {other}")
            files = [Path(name) for name in args.files]
            if any(p.is_absolute() or ".." in p.parts or not p.parts for p in files):
                raise ValueError("Dateien relativ zum Repository angeben.")
            state["claims"][path] = dict(
                owner=args.owner, issue=args.issue, task=args.task, branch=row["branch"],
                since=datetime.now().astimezone().isoformat(timespec="minutes"),
                files=sorted({str(p) for p in files}),
            )
        with tempfile.NamedTemporaryFile("w", dir=file.parent, delete=False) as tmp:
            json.dump(state, tmp, ensure_ascii=False, indent=2)
        os.replace(tmp.name, file)


def load(file):
    if not file.exists():
        return {"clones": {}, "claims": {}}
    return json.loads(file.read_text())


def describe(row):
    if "error" in row:
        details = [row.get("branch", ""), *row.get("flags", [])]
        if row.get("claim"):
            details.append(row["claim"]["owner"])
        return ["Prüfen · " + row["error"], *filter(None, details)]
    issue = " ".join("#" + n for n in row["issues"])
    first = f"{issue}  {row['branch']}  {row['head']}".strip()
    claim = row.get("claim")
    owner = f"{claim['owner']} · {claim['task']} · seit {claim['since']}" if claim else "Keine Anmeldung"
    stats = f"{len(row['dirty'])} offen · {len(row['committed'])} im Branch ({row['base']})"
    return [first, owner, stats, *row["flags"]]


def report(rows, html):
    conflicts = overlaps(rows)
    now = datetime.now().astimezone().strftime("%d.%m.%Y %H:%M %Z")
    title = f"{len(rows)} Einträge · {len(conflicts)} gemeinsame Pfade"
    # Show potential concurrent edits before overlaps with historical commits.
    def active_count(item):
        return sum(kind != "Commit" for _, kind in item[1])

    if html:
        print(PAGE, "<header>LAMA_ITW  /  LOKAL ·", now, "</header><h1>", title, "</h1><main>")
    else:
        print(title, "·", now)
    for row in rows:
        first, *info = describe(row)
        path = row["path"]
        if html:
            print("<article><strong>", escape(first), "</strong><p>", escape(path), "</p>")
            for detail in info:
                print("<div>", escape(detail), "</div>")
            for label, files in [("Offen", row.get("dirty")), ("Im Branch", row.get("committed")),
                                 ("Geplant", row.get("claim", {}).get("files"))]:
                if files:
                    print(f"<details><summary>{label} ({len(files)})</summary><pre>",
                          escape("\n".join(sorted(files))), "</pre></details>")
            print("</article>")
        else:
            print(f"\n{first}\n  {path}\n  " + " · ".join(info))
    ordered = sorted(conflicts.items(), key=active_count, reverse=True)
    if html:
        print("</main>")
        if ordered:
            matrix(rows, ordered)
    elif ordered:
        print("\nGemeinsame Pfade")
        for name, entries in ordered:
            labels = " · ".join(f"{Path(path).name} ({kind})" for path, kind in entries)
            print(f"  ! {name}  {labels}")
    note = "Momentaufnahme. Gemeinsame Pfade sind Hinweise. Ignorierte Daten bleiben unsichtbar."
    print(f"<footer>{note}</footer></body></html>" if html else "\n" + note)


def matrix(rows, ordered):
    involved = {path for _, entries in ordered for path, _ in entries}
    columns = [row for row in rows if row["path"] in involved]
    print('<h2>Gemeinsame Pfade</h2><section><table><thead><tr><th>Datei</th>')
    for row in columns:
        label = " ".join("#" + n for n in row.get("issues", [])) or Path(row["path"]).name
        print(f'<th title="{escape(row["path"])}">{escape(label)}</th>')
    print("</tr></thead><tbody>")
    for name, entries in ordered:
        sources = dict(entries)
        print(f'<tr><td>{escape(name)}</td>')
        for row in columns:
            status = sources.get(row["path"], "–")
            style = "active" if status not in ("–", "Commit") else ""
            print(f'<td class="{style}">{status.replace("+", " + ")}</td>')
        print("</tr>")
    print("</tbody></table></section>")


PAGE = """<!doctype html><html lang="de"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LAMA_ITW · Worktrees</title><style>
body{max-width:1120px;margin:2rem auto;padding:0 18px;background:#f4f6f7;color:#152e38;
font:15px/1.5 system-ui;overflow-wrap:anywhere}
header,footer,p{color:#516876;font-size:.86rem}header{letter-spacing:.08em}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:12px}
article,section{background:white;border:1px solid #d5dfe2;border-radius:10px;padding:16px}
strong{color:#00695c}summary{cursor:pointer;color:#175e8a}pre{white-space:pre-wrap}
p{margin:.4em 0}section{overflow:auto;padding:0}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
td,th{text-align:center;border-bottom:1px solid #e6ecef;padding:.52rem .7rem}
th{background:#e8eff2}td:first-child,th:first-child{text-align:left}
td:first-child{font:13px monospace}td.active{background:#fff5da;color:#7f4208}
footer{margin-top:24px}
</style><body>"""


def issue_number(value):
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise argparse.ArgumentTypeError("Positive Issue-Nummer erwartet.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", action="store_true", help="HTML snapshot on stdout")
    actions = parser.add_subparsers(dest="action")
    for action in ("register", "unregister", "claim", "release"):
        sub = actions.add_parser(action)
        sub.add_argument("--path", default=".", help="Checkout (default current directory)")
        if action in ("register", "claim"):
            sub.add_argument("issue", type=issue_number)
        if action in ("claim", "release"):
            sub.add_argument("--owner", required=True, help="Unique chat or agent name")
        if action == "claim":
            sub.add_argument("--task", required=True)
            sub.add_argument("--files", nargs="+", required=True, help="Repo-relative file paths")
    args = parser.parse_args()
    if any(not value.strip() for value in (getattr(args, "owner", "-"), getattr(args, "task", "-"))):
        parser.error("Owner und Aufgabe dürfen nicht leer sein.")
    try:
        folder = Path(git(ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"))
        file = folder / "lama-worktrees.json"
        if args.action:
            update(file, args)
        report(list(inventory(load(file))), args.html)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
