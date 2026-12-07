#!/usr/bin/env python3
# True 3-way rebuild: for every file the fork edited since the fork point,
# merge upstream(ee4671584) with strix/master using 9048bad8d as ancestor.
import subprocess, os, tempfile, shutil, sys
os.chdir(r"D:/User/Documents/Llama/llama.cpp")
UP, ANC, FORK = "ee4671584", "9048bad8d", "strix/master"

def show(ref, f):
    r = subprocess.run(["git", "show", f"{ref}:{f}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None

names = subprocess.run(["git", "diff", "--name-only", ANC, FORK],
                       capture_output=True, text=True).stdout.splitlines()
TMP = tempfile.mkdtemp()
clean = []
conf = []
skipped = []
for f in names:
    if not os.path.isfile(f):
        continue
    U, A, B = show(UP, f), show(ANC, f), show(FORK, f)
    if U is None or A is None or B is None:
        skipped.append(f); continue
    if A == B:
        continue                      # no fork edit
    if U == A:                        # upstream untouched since fork point -> fork wins
        open(f, "wb").write(B); clean.append(f); continue
    a, b, u = (os.path.join(TMP, n) for n in ("A", "B", "U"))
    open(u, "wb").write(U); open(a, "wb").write(A); open(b, "wb").write(B)
    r = subprocess.run(["git", "merge-file", "-p", u, a, b], capture_output=True)
    out = r.stdout
    if r.returncode == 0 and b"<<<<<<<" not in out:
        open(f, "wb").write(out); clean.append(f)
    else:
        open(f, "wb").write(out); conf.append(f)
shutil.rmtree(TMP, ignore_errors=True)
print(f"clean={len(clean)} conflicts={len(conf)} skipped_not_in_all={len(skipped)}")
print("CONFLICTS:")
for c in conf: print("  ", c)
