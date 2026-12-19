"""Read-only replay support for TL12/TL13. Never changes the archived trial files."""
import ast
import base64
from pathlib import Path
from hope_pick import decode
from whole50_run import b, ROOT, audit


def same_messages(actual, expected):
    # CDR alignment following the six-byte "world\0" string is unspecified.
    # Require equality of every decoded field AND of every non-padding byte.
    if len(actual) != 2 or len(expected) != 2:
        return False
    for a,b_ in zip(actual,expected):
        if decode(a) != decode(b_):
            return False
        x,y = [base64.b64decode(r["m"]["cdr_base64"],validate=True) for r in (a,b_)]
        if x[:22] != y[:22] or x[28:] != y[28:]:
            return False
    return True


def trial_code(path):
    tree = ast.parse(path.read_text())
    tree.body = [item for item in tree.body if not
                 (isinstance(item, ast.FunctionDef) and item.name in ("verify_one","verify"))]
    return ast.dump(tree)


def check_run(out):
    """Allow offline review fixes only. Require identical run logic and frozen hashes."""
    man = b.load(out/"manifest.json")
    assert man["contract"].startswith(("EXP-20261219-TL12-", "EXP-20261219-TL13-"))
    for key, root in (("snapshot",out), ("inputs",ROOT), ("implementation",ROOT)):
        for name,h in man[key].items():
            p = root/name
            if audit.sha(p) == h:
                continue
            assert key == "implementation" and name in (
                "scripts/table_lift/sensor_screen.py","scripts/table_lift/physx_screen.py")
            original = out/"frozen"/Path(name).name
            assert audit.sha(original) == h and trial_code(original) == trial_code(p), name
    return man
