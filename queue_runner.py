"""Keeps at most two GPU notebook sessions running per account and starts the next queued notebook when one ends.
Accounts are aliases; names and tokens come from the environment, notebooks from an encrypted bundle unpacked by the workflow.
Command output is never printed, because it can contain names. State: state.json, log: queue.log."""
import datetime as dt, json, os, re, subprocess, sys, tempfile, time
STOP = dt.datetime(2026, 12, 28, 10, 30, tzinfo=dt.timezone.utc)  # no session may be expected to end later
HOURS = {"base": 11, "m2f": 7.7, "yolo": 8}; POLL, LOOP = 300, 5.2 * 3600
now = lambda: dt.datetime.now(dt.timezone.utc); BUNDLE = os.environ.get("BUNDLE_DIR", "bundle")

def log(m):
    line = now().strftime("%m-%d %H:%M UTC  ") + m; print(line, flush=True); open("queue.log", "a", encoding="utf-8").write(line + "\n")

def cli(a, *args, timeout=600):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TOKEN_", "NAME_", "GH_", "BUNDLE_"))}
    env.update(KAGGLE_API_TOKEN=os.environ["TOKEN_" + a], PYTHONIOENCODING="utf-8")
    try:
        p = subprocess.run(["kaggle", *args], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired: return -1, "timeout"

def status(a, slug):
    m = re.search(r"KernelWorkerStatus\.(\w+)", cli(a, "kernels", "status", f"{os.environ['NAME_' + a]}/{slug}", timeout=120)[1]); return m and m.group(1)

def session_log(a, slug):
    with tempfile.TemporaryDirectory() as d:
        cli(a, "kernels", "output", f"{os.environ['NAME_' + a]}/{slug}", "-p", d, "--file-pattern", r"NOMATCH_^$", "-o"); f = f"{d}/{slug}.log"
        return open(f, encoding="utf-8", errors="replace").read() if os.path.exists(f) else ""

def push(a, slug, resume):
    d = f"{BUNDLE}/{a}/{slug}"; mf = f"{d}/kernel-metadata.json"; m = json.load(open(mf)); assert m["is_private"] is True
    m["kernel_sources"] = [m["id"]] if resume else []; json.dump(m, open(mf, "w")); rc, out = cli(a, "kernels", "push", "-p", d); low = out.lower()
    if rc == 0 and "successfully" in low and "error" not in low: return "ok"
    return "two sessions already in use" if "session count" in low else "weekly quota used" if "quota" in low else "push refused or connection failed"

def step(a, s):
    keep = []
    for it in s["active"]:
        k = status(a, it["slug"])
        if k == "RUNNING" and not it.get("run"): it["run"] = time.time(); log(f"running  {a} {it['slug']}")
        if k in (None, "RUNNING", "QUEUED", "NEW") or (not it.get("run") and time.time() - it["t"] < 240): keep.append(it); continue
        txt = session_log(a, it["slug"]); h = (time.time() - it.get("run", it["t"])) / 3600
        if not txt and it.get("nolog", 0) < 3: it["nolog"] = it.get("nolog", 0) + 1; keep.append(it); continue
        if "Evaluation complete: " in txt or "PACK DONE" in txt: s["done"].append(it["slug"]); log(f"DONE     {a} {it['slug']} after {h:.1f} h" + (" (some jobs skipped)" if "SKIPPED " in txt else ""))
        elif k == "COMPLETE" and ("to resume" in txt or "evaluation deferred" in txt): s["queue"].insert(0, "RESUME " + it["slug"]); log(f"PAUSED   {a} {it['slug']} after {h:.1f} h, resume queued")
        else: s["failed"].append(it["slug"]); log(f"FAILED   {a} {it['slug']} ({k}) after {h:.1f} h")
    s["active"] = keep
    while len(s["active"]) < 2 and s["queue"]:
        item = s["queue"][0]; slug = item.split()[-1]; res = item.startswith("RESUME"); need = 2 if res else next(v for k, v in HOURS.items() if k in slug)
        if now() + dt.timedelta(hours=need) > STOP: s["queue"].pop(0); s["failed"].append(slug); log(f"DROPPED  {a} {slug}: would end after the deadline"); continue
        r = "ok" if not res and status(a, slug) else push(a, slug, res)  # a run that already exists is adopted, never started twice
        if r == "ok": s["queue"].pop(0); s["active"].append({"slug": slug, "t": time.time()}); s["why"] = ""; log(f"pushed   {a} {slug}" + (" (resume)" if res else ""))
        else:
            if s.get("why") != r: s["why"] = r; log(f"WAITING  {a} {slug}: {r}")
            break

def git(*c): return subprocess.run(["git", *c], capture_output=True, text=True)
def save(st):
    json.dump(st, open("state.json", "w"), indent=1); git("add", "state.json", "queue.log")
    if git("diff", "--cached", "--quiet").returncode:
        git("commit", "-m", "update state")
        for _ in range(3):
            if git("push").returncode == 0: return
            git("pull", "--rebase"); time.sleep(5)
        print("state could not be saved", flush=True)

def main():
    st = json.load(open("state.json")); t0 = time.time(); left = lambda: any(s["active"] or s["queue"] for s in st.values())
    if not left(): print("nothing left to do"); return
    for a in st:
        m = re.search(r"GPU\s+([\d.]+)h\s+([\d.]+)h", cli(a, "quota", timeout=120)[1]); print(f"{a}: " + (f"{m[1]} h used, {m[2]} h left" if m else "quota not readable"), flush=True)
    while left():
        for a in st:
            try: step(a, st[a])
            except Exception as e: print(f"{a}: {type(e).__name__}", flush=True)
        save(st)
        if "--once" in sys.argv: return
        if time.time() - t0 > LOOP: open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a").write("again=1\n"); return
        if left(): time.sleep(POLL)
    log("ALL FINISHED"); save(st)
if __name__ == "__main__": main()
