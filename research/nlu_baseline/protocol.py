"""Frozen-set protocol for the NLU experiments.

A frozen evaluation set (dataset_test.json, dataset_test2.json) exists to judge an extractor once.
Every extra look at it costs credibility, because tuning against it makes later scores optimistic.
This module makes that discipline checkable instead of a promise:

  freeze  record the SHA-256 of a set in frozen_hashes.json (append-only history, with a note)
  gate    refuse to run a frozen set unless it was frozen, its content still matches the latest frozen
          hash (a renamed copy is recognised by content), and --final was given
  retire  declare a frozen set no longer held out (its failures were read); it then behaves like a development set
  log     append every run to test_runs.log with the data hash and a hash of the extractor's code
          (its module plus the local modules it imports), so "how many looks has this extractor
          version had at this set" can be answered

Limits: this is tamper-EVIDENCE for one honest developer, not security. The code hash covers a module, the
local modules it imports, and the data files the module lists in a top-level `DATA_DEPENDENCIES = [...]`
(for example the training sets of a learned extractor). Anything else an extractor loads (cached model
weights, files not declared) is not covered, so record such changes in the --note. Editing the registry
or the log by hand defeats it.

    python protocol.py --selftest
"""
import ast
import collections
import datetime
import hashlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.join(HERE, "frozen_hashes.json")
RUN_LOG = os.path.join(HERE, "test_runs.log")

GATED_NAMES = ("dataset_test.json", "dataset_test2.json", "dataset_test3.json")
HARNESS_FILES = {"evaluate.py", "compare.py", "compare_all.py", "protocol.py", "cv.py", "cv_c2.py"}

Gate = collections.namedtuple("Gate", "gated key data_hash warnings")


class ProtocolError(Exception):
    """The requested run would break the frozen-set protocol."""


# ---------------------------------------------------------------- hashing

def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def code_closure(module_name, search_dir=HERE):
    """The module file plus the local modules it imports, transitively. Harness files are excluded."""
    seen, found, stack = set(), [], [module_name]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        path = os.path.join(search_dir, name + ".py")
        if not os.path.isfile(path) or os.path.basename(path) in HARNESS_FILES:
            continue
        found.append(path)
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                stack.extend(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                stack.append(node.module.split(".")[0])
    return sorted(found)


def declared_data_files(module_path):
    """Names listed in a module's top-level `DATA_DEPENDENCIES = [...]` (files its behaviour is learned from)."""
    with open(module_path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DATA_DEPENDENCIES" for t in node.targets):
            try:
                return [str(x) for x in ast.literal_eval(node.value)]
            except (ValueError, SyntaxError):
                raise ProtocolError(f"{os.path.basename(module_path)}: DATA_DEPENDENCIES must be a literal list of file names")
    return []


def code_hash(spec, search_dir=HERE):
    """Hash of the code behind an extractor spec, plus any data files its modules declare in DATA_DEPENDENCIES
    (for example the files a learned extractor is trained on). Built-in fakes (no ':') return 'builtin'."""
    if ":" not in spec:
        return "builtin"
    files = code_closure(spec.split(":", 1)[0], search_dir)
    if not files:
        return "unresolved"
    data = sorted({name for path in files for name in declared_data_files(path)})
    h = hashlib.sha256()
    for path in files:
        h.update(os.path.basename(path).encode("utf-8") + b"\0")
        with open(path, "rb") as f:
            h.update(f.read() + b"\0")
    for name in data:
        path = os.path.join(search_dir, name)
        if not os.path.isfile(path):
            raise ProtocolError(f"declared data dependency {name} does not exist in {search_dir}")
        h.update(b"DATA:" + name.encode("utf-8") + b"\0")
        with open(path, "rb") as f:
            h.update(f.read() + b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------- registry

def _read_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"{path} is not valid JSON ({exc}); restore it before running a frozen set")


def load_registry(path=REGISTRY):
    data = _read_json(path, {"files": {}})
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise ProtocolError(f"{path} does not have the expected shape (an object with a 'files' object)")
    return data


def freeze(path, note="", registry_path=REGISTRY, now=None):
    """Append the file's current hash to its history. Returns ('frozen' | 'unchanged', entry)."""
    key, digest = os.path.basename(path), sha256_file(path)
    registry = load_registry(registry_path)
    entries = registry["files"].setdefault(key, [])
    if entries and entries[-1]["sha256"] == digest:
        return "unchanged", entries[-1]
    entry = {"sha256": digest,
             "frozen_at": (now or datetime.datetime.now()).isoformat(timespec="seconds"),
             "note": note}
    entries.append(entry)
    with open(registry_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(registry, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return "frozen", entry


def retire(path, note="", registry_path=REGISTRY, now=None):
    """Retire the latest frozen version: it has been looked at (for example its failures were read), so it is no longer a
    valid held-out set and may be used for development. Returns ('retired' | 'unchanged', entry)."""
    key, state, _ = classify(path, registry_path)
    registry = load_registry(registry_path)
    if state == "retired":
        return "unchanged", registry["files"][key][-1]
    if state != "frozen_ok":
        raise ProtocolError(f"{key} can only be retired while it is frozen and unchanged (state: {state})")
    entry = registry["files"][key][-1]
    entry["retired"] = {"at": (now or datetime.datetime.now()).isoformat(timespec="seconds"), "note": note}
    with open(registry_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(registry, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return "retired", entry


def classify(path, registry_path=REGISTRY):
    """Return (key, state, digest). state is one of:
       not_gated        not a frozen set, no restrictions
       unfrozen         a gated name that was never frozen
       frozen_ok        content equals the latest frozen version
       retired          content equals the latest frozen version, which was retired (no longer held out; free to use)
       frozen_modified  name is registered but the content matches no frozen version
       older_version    content equals an OLDER frozen version, not the latest
    A copy under another name is recognised by content and reported under the original key."""
    name, digest = os.path.basename(path), sha256_file(path)
    files = load_registry(registry_path)["files"]
    latest_keys = [k for k, es in files.items() if es and es[-1]["sha256"] == digest]
    if latest_keys:
        key = name if name in latest_keys else latest_keys[0]
        return key, ("retired" if files[key][-1].get("retired") else "frozen_ok"), digest
    older_keys = [k for k, es in files.items() if any(e["sha256"] == digest for e in es)]
    if older_keys:
        return older_keys[0], "older_version", digest
    if name in files:
        return name, "frozen_modified", digest
    if name in GATED_NAMES:
        return name, "unfrozen", digest
    return name, "not_gated", digest


# ---------------------------------------------------------------- run log

def read_log(path=RUN_LOG):
    """Rows of {ts, spec, file, data, code}. Older 3-column lines have unrecorded hashes ('?')."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            parts += ["?"] * (5 - len(parts))
            rows.append({"ts": parts[0], "spec": parts[1], "file": parts[2], "data": parts[3], "code": parts[4]})
    return rows


def record_run(key, data_hash, spec, code_h, log_path=RUN_LOG, now=None):
    stamp = (now or datetime.datetime.now()).isoformat(timespec="seconds")
    with open(log_path, "a", encoding="utf-8", newline="\n") as f:
        f.write("\t".join([stamp, spec, key, data_hash[:12], code_h[:12]]) + "\n")


# ---------------------------------------------------------------- the gate

def check_gate(path, final, extractors, registry_path=REGISTRY, log_path=RUN_LOG):
    """Decide whether `path` may be run. `extractors` is a list of (spec, code_hash).
    Returns Gate(gated, key, data_hash, warnings) or raises ProtocolError."""
    key, state, digest = classify(path, registry_path)
    if state in ("not_gated", "retired"):
        return Gate(False, key, digest, [])
    freeze_hint = f"python evaluate.py --freeze {'test2' if 'test2' in key else 'test'} --note \"why\""
    if state == "unfrozen":
        raise ProtocolError(f"{key} is a gated evaluation set that has not been frozen. "
                            f"Review its labels first, then freeze it: {freeze_hint}")
    if state == "frozen_modified":
        latest = load_registry(registry_path)["files"][key][-1]["sha256"]
        raise ProtocolError(f"{key} differs from every frozen version (frozen {latest[:12]}, found {digest[:12]}). "
                            f"If the change is deliberate, re-freeze with a note explaining why "
                            f"({freeze_hint}); results from before the change are then not comparable.")
    if state == "older_version":
        raise ProtocolError(f"{key} matches an OLDER frozen version, not the latest one.")
    if not final:
        raise ProtocolError(f"{key} is a frozen evaluation set. Run it only when the extractor is finished, "
                            f"and pass --final. Every run is logged in {os.path.basename(log_path)}.")

    warnings = []
    rows = read_log(log_path)
    for spec, code_h in extractors:
        runs = [r for r in rows if r["spec"] == spec and r["file"] == key]
        if not runs:
            continue
        same = [r for r in runs if r["code"] == code_h[:12]]
        other = {r["code"] for r in runs if r["code"] != code_h[:12]}
        if same:
            warnings.append(f"{spec} already ran on {key} with identical code ({len(same)} earlier run(s)); "
                            f"the result cannot differ.")
        if other:
            warnings.append(f"{spec} already looked at {key} with different or unrecorded code "
                            f"({len(other)} earlier version(s)). This is look #{len(other) + 1}; scores are "
                            f"optimistic because the set has already influenced development.")
    return Gate(True, key, digest, warnings)


# ---------------------------------------------------------------- self-test

def selftest():
    checks = []

    def check(name, ok):
        checks.append((name, bool(ok)))

    def refuses(fn, *words):
        try:
            fn()
        except ProtocolError as exc:
            return all(w.lower() in str(exc).lower() for w in words)
        return False

    def write(path, text):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    with tempfile.TemporaryDirectory() as tmp:
        reg, log = os.path.join(tmp, "reg.json"), os.path.join(tmp, "runs.log")
        test = os.path.join(tmp, "dataset_test.json")
        test2 = os.path.join(tmp, "dataset_test2.json")
        dev = os.path.join(tmp, "dataset_dev.json")
        write(test, '{"examples": [1]}')
        write(test2, '{"examples": [2]}')
        write(dev, '{"examples": [3]}')

        gate = lambda p, final=True, ex=(("x:f", "c" * 64),): check_gate(p, final, list(ex), reg, log)

        # gated name that was never frozen
        check("unfrozen gated set is refused even with --final, and the message says to freeze",
              refuses(lambda: gate(test2), "not been frozen", "freeze"))
        check("non-gated file needs no --final and no freezing",
              gate(dev, final=False).gated is False)

        # freeze and verify
        status, entry = freeze(test, "first", reg)
        check("freeze records the hash", status == "frozen" and entry["sha256"] == sha256_file(test))
        check("freezing an unchanged file again is a no-op (history stays at 1)",
              freeze(test, "again", reg)[0] == "unchanged" and len(load_registry(reg)["files"]["dataset_test.json"]) == 1)
        check("frozen set without --final is refused", refuses(lambda: gate(test, final=False), "--final"))
        g = gate(test)
        check("frozen set with --final is allowed and has no warnings", g.gated and g.key == "dataset_test.json" and not g.warnings)

        # modification, re-freeze, older versions
        old_text = open(test, encoding="utf-8").read()
        write(test, '{"examples": [1, 1]}')
        check("modified frozen set is refused and the message says it differs",
              refuses(lambda: gate(test), "differs", "re-freeze"))
        freeze(test, "relabelled two items", reg)
        check("re-freeze appends to the history (2 entries) and the new content is accepted",
              len(load_registry(reg)["files"]["dataset_test.json"]) == 2 and gate(test).gated)
        older = os.path.join(tmp, "copy_of_old.json")
        write(older, old_text)
        check("content equal to an OLDER frozen version is refused", refuses(lambda: gate(older), "older"))

        # a renamed copy is recognised by content and logged under the original key
        clone = os.path.join(tmp, "scratch_copy.json")
        write(clone, open(test, encoding="utf-8").read())
        check("a renamed copy of a frozen set is still gated (needs --final) and keyed to the original",
              refuses(lambda: gate(clone, final=False), "--final") and gate(clone).key == "dataset_test.json")

        # run log semantics
        spec, code_a, code_b = "mod:extract", "a" * 64, "b" * 64
        check("first run of an extractor warns about nothing",
              gate(test, ex=((spec, code_a),)).warnings == [])
        record_run("dataset_test.json", sha256_file(test), spec, code_a, log)
        w = gate(test, ex=((spec, code_a),)).warnings
        check("same extractor, same code, second run warns it is identical", len(w) == 1 and "identical" in w[0])
        w = gate(test, ex=((spec, code_b),)).warnings
        check("same extractor, changed code warns this is look #2", len(w) == 1 and "look #2" in w[0])
        check("a different extractor on the same set warns about nothing",
              gate(test, ex=(("other:extract", code_a),)).warnings == [])
        check("the same extractor on a different frozen set warns about nothing",
              (freeze(test2, "n", reg) and gate(test2, ex=((spec, code_a),)).warnings == []))
        with open(log, "a", encoding="utf-8") as f:
            f.write("2026-10-07T20:14:15\told:extract\tdataset_test.json\n")   # legacy 3-column line
        w = gate(test, ex=(("old:extract", code_a),)).warnings
        check("a legacy 3-column log line counts as an earlier look with unrecorded code",
              len(w) == 1 and "look #2" in w[0])

        # retiring a set that has been looked at
        retire_target = os.path.join(tmp, "dataset_test2.json")
        check("retiring a frozen, unchanged set works and is recorded",
              retire(retire_target, "read after the runs", reg)[0] == "retired"
              and load_registry(reg)["files"]["dataset_test2.json"][-1]["retired"]["note"] == "read after the runs")
        check("a retired set no longer needs --final or freezing and is not logged as a gated run",
              gate(retire_target, final=False).gated is False)
        check("retiring twice is a no-op", retire(retire_target, "again", reg)[0] == "unchanged")
        check("an unfrozen set cannot be retired", refuses(lambda: retire(dev, "x", reg), "frozen"))
        write(retire_target, '{"examples": [2, 2]}')
        check("editing a retired set and freezing it again makes a new, gated version",
              freeze(retire_target, "new version", reg)[0] == "frozen" and refuses(lambda: gate(retire_target, final=False), "--final"))

        # broken registry
        bad = os.path.join(tmp, "bad.json")
        write(bad, "{not json")
        check("a corrupted registry is reported, not ignored",
              refuses(lambda: check_gate(test, True, [], bad, log), "not valid json"))

        # code hashing and import closure
        write(os.path.join(tmp, "dep.py"), "X = 1\n")
        write(os.path.join(tmp, "cand.py"), "import dep\nfrom evaluate import score_example\ndef extract(u):\n    return {}\n")
        write(os.path.join(tmp, "evaluate.py"), "pass\n")
        write(os.path.join(tmp, "unrelated.py"), "Y = 2\n")
        names = [os.path.basename(p) for p in code_closure("cand", tmp)]
        check("code closure = module + local imports, excluding harness files and unrelated files",
              names == ["cand.py", "dep.py"])
        h1 = code_hash("cand:extract", tmp)
        check("code hash is stable across calls", h1 == code_hash("cand:extract", tmp))
        write(os.path.join(tmp, "dep.py"), "X = 2\n")
        check("code hash changes when an imported local module changes", h1 != code_hash("cand:extract", tmp))
        h2 = code_hash("cand:extract", tmp)
        write(os.path.join(tmp, "unrelated.py"), "Y = 3\n")
        check("code hash ignores unrelated files", h2 == code_hash("cand:extract", tmp))
        check("built-in fake extractors hash to 'builtin'", code_hash("oracle", tmp) == "builtin")

        # data dependencies: a learned extractor's training files are part of its identity
        write(os.path.join(tmp, "learned.py"), 'DATA_DEPENDENCIES = ["train.json"]\ndef extract(u):\n    return {}\n')
        write(os.path.join(tmp, "train.json"), '{"a": 1}')
        d1 = code_hash("learned:extract", tmp)
        check("a declared data dependency is included in the hash and stays stable",
              d1 == code_hash("learned:extract", tmp) and d1 != code_hash("cand:extract", tmp))
        write(os.path.join(tmp, "train.json"), '{"a": 2}')
        check("the hash changes when a declared data file changes", d1 != code_hash("learned:extract", tmp))
        os.remove(os.path.join(tmp, "train.json"))
        check("a declared data file that is missing is an error, not silently ignored",
              refuses(lambda: code_hash("learned:extract", tmp), "does not exist"))
        write(os.path.join(tmp, "badlearned.py"), 'DATA_DEPENDENCIES = [x for x in range(3)]\n')
        check("a non-literal DATA_DEPENDENCIES is rejected",
              refuses(lambda: code_hash("badlearned:extract", tmp), "literal"))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failed = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} protocol self-test checks passed"
          + ("" if not failed else "; FAILED: " + "; ".join(failed)))
    return 0 if not failed else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print(__doc__)
