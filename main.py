#!/usr/bin/env python3
"""aislop-scanner: scan codebases for AI-generated slop patterns."""
import ast
import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

# --- Default rule weights (can be overridden via JSON config) ---
DEFAULT_WEIGHTS = {
    "obvious_comments": 1.0,
    "verbose_docstrings": 1.5,
    "todo_clusters": 2.0,
    "uniform_func_sizes": 1.0,
    "repetitive_boilerplate": 1.2,
    "hallucinated_imports": 3.0,
    "dead_code": 2.5,
}

# --- Heuristic thresholds ---
OBVIOUS_COMMENT_RE = re.compile(
    r"#\s*(increment|initialize|loop through|return the |set \w+ to |create a new )",
    re.IGNORECASE,
)
TODO_RE = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
VERBOSE_DOCSTRING_NAMES = {"main", "run", "init", "process", "handle"}

# --- File handling ---
TEXT_EXTS = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".rb"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}


def collect_files(path: Path, diff_only: bool, root: Path) -> list[Path]:
    if diff_only:
        try:
            out = subprocess.check_output(
                ["git", "-C", str(root), "diff", "--name-only", "HEAD"],
                stderr=subprocess.DEVNULL, text=True,
            )
            files = [root / f for f in out.splitlines() if f]
            return [f for f in files if f.suffix in TEXT_EXTS and f.exists()]
        except (subprocess.CalledProcessError, FileNotFoundError):
            return []
    out = []
    for p in path.rglob("*"):
        if p.is_file() and p.suffix in TEXT_EXTS and not any(d in p.parts for d in SKIP_DIRS):
            out.append(p)
    return out


def scan_python(content: str, weights: dict) -> tuple[float, list[dict]]:
    score, issues = 0.0, []
    lines = content.splitlines()
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return 5.0 * weights["hallucinated_imports"], [
            {"rule": "parse_error", "msg": "Python file failed to parse"}]

    # Obvious comments
    obv = sum(1 for l in lines if OBVIOUS_COMMENT_RE.search(l))
    if obv >= 3:
        score += obv * weights["obvious_comments"] * 0.2
        issues.append({"rule": "obvious_comments", "msg": f"{obv} obvious comments"})

    # TODO clusters
    todos = sum(1 for l in lines if TODO_RE.search(l))
    if todos >= 3:
        score += todos * weights["todo_clusters"] * 0.3
        issues.append({"rule": "todo_clusters", "msg": f"{todos} TODO/FIXME markers"})

    # Verbose docstrings
    doc_count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (node.name in VERBOSE_DOCSTRING_NAMES
                    and ast.get_docstring(node) and len(ast.get_docstring(node)) > 120):
                doc_count += 1
    if doc_count:
        score += doc_count * weights["verbose_docstrings"]
        issues.append({"rule": "verbose_docstrings", "msg": f"{doc_count} verbose docstrings"})

    # Uniform function sizes
    sizes = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sizes.append(node.end_lineno - node.lineno + 1)
    if len(sizes) >= 5:
        avg = sum(sizes) / len(sizes)
        if avg > 0 and all(abs(s - avg) / avg < 0.15 for s in sizes):
            score += weights["uniform_func_sizes"]
            issues.append({"rule": "uniform_func_sizes", "msg": "suspiciously uniform sizes"})

    # Hallucinated / unused imports
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.extend(a.asname or a.name for a in node.names)
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            n = node.value
            while isinstance(n, ast.Attribute):
                n = n.value
            if isinstance(n, ast.Name):
                used.add(n.id)
    dead = [i for i in imports if i not in used]
    if dead:
        score += len(dead) * weights["dead_code"]
        issues.append({"rule": "dead_code", "msg": f"{len(dead)} unused imports: {dead[:3]}"})

    # Hallucinated: import name never seen locally and not stdlib top-level
    stdlib = sys.stdlib_module_names if hasattr(sys, "stdlib_module_names") else set()
    hallu = [i for i in imports if i not in stdlib and not (root_path / f"{i}.py").exists()
             and i not in used and not _try_import(i)]
    if hallu:
        score += len(hallu) * weights["hallucinated_imports"]
        issues.append({"rule": "hallucinated_imports", "msg": f"suspicious: {hallu[:3]}"})

    return round(score, 2), issues


root_path = Path(".")


def _try_import(name: str) -> bool:
    try:
        __import__(name.split(".")[0])
        return True
    except Exception:
        return False


def scan_generic(content: str, weights: dict) -> tuple[float, list[dict]]:
    score, issues = 0.0, []
    lines = content.splitlines()
    obv = sum(1 for l in lines if OBVIOUS_COMMENT_RE.search(l))
    todos = sum(1 for l in lines if TODO_RE.search(l))
    if obv >= 3:
        score += obv * weights["obvious_comments"] * 0.2
        issues.append({"rule": "obvious_comments", "msg": f"{obv} obvious comments"})
    if todos >= 3:
        score += todos * weights["todo_clusters"] * 0.3
        issues.append({"rule": "todo_clusters", "msg": f"{todos} TODO markers"})
    # Repetitive boilerplate: repeated consecutive identical lines
    dup = sum(1 for a, b in zip(lines, lines[1:]) if a.strip() and a == b)
    if dup >= 4:
        score += dup * weights["repetitive_boilerplate"] * 0.2
        issues.append({"rule": "repetitive_boilerplate", "msg": f"{dup} duplicated lines"})
    return round(score, 2), issues


def scan_file(path: Path, weights: dict) -> dict:
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {"file": str(path), "score": 0.0, "issues": [{"rule": "io_error", "msg": "unreadable"}]}
    if path.suffix == ".py":
        s, iss = scan_python(content, weights)
    else:
        s, iss = scan_generic(content, weights)
    return {"file": str(path), "score": s, "issues": iss}


def load_weights(config: str | None) -> dict:
    w = DEFAULT_WEIGHTS.copy()
    if config and os.path.exists(config):
        try:
            data = json.loads(Path(config).read_text())
            w.update({k: float(v) for k, v in data.items() if k in w})
        except Exception:
            pass
    return w


def main():
    ap = argparse.ArgumentParser(prog="aislop-scan", description="Scan for AI-generated slop")
    ap.add_argument("path", help="path to repo or directory")
    ap.add_argument("--diff", action="store_true", help="only scan changed files")
    ap.add_argument("--json", action="store_true", help="JSON output")
    ap.add_argument("--config", help="path to JSON config of rule weights")
    args = ap.parse_args()

    global root_path
    root_path = Path(args.path).resolve()
    weights = load_weights(args.config)
    files = collect_files(root_path, args.diff, root_path)
    if not files:
        print("No files to scan.", file=sys.stderr)
        return 1

    results = [scan_file(f, weights) for f in files]
    overall = round(sum(r["score"] for r in results) / max(len(results), 1), 2)

    if args.json:
        print(json.dumps({"overall_score": overall, "files": results}, indent=2))
    else:
        print(f"\n=== AI Slop Report ===  overall score: {overall}\n")
        for r in sorted(results, key=lambda x: -x["score"]):
            tag = "SLOP" if r["score"] >= 5 else "ok  " if r["score"] < 2 else "warn"
            print(f"[{tag}] {r['score']:5.2f}  {r['file']}")
            for i in r["issues"]:
                print(f"          - {i['rule']}: {i['msg']}")
        print(f"\nScanned {len(results)} file(s).")
    return 0 if overall < 5 else 2


if __name__ == "__main__":
    sys.exit(main())