# Report the fits that have not finished:
#
#   snakemake status --cores 1 --nolock         # add --configfile config/test.yaml for the test
#
# (--nolock: it can run while the pipeline itself is running)
#
# A fit is
#   done      fit.json without an error
#   timeout   stopped at the time limit (90% of its `runtime`)
#   failed    finished with an error (see its log)
#   started   has a log but no fit.json: still running, or killed by Slurm
#             (e.g. out of memory: check the log and the Slurm log)
#   missing   not started
# Prints a table per study and writes
#   results/status/unfinished.tsv   one row per unfinished fit: state, the
#                                   resources it had, its log, the message
#   results/status/rerun.txt        their fit.json paths, to rerun them only:
#       snakemake --profile profiles/genomedk --rerun-triggers mtime \
#                 --forcerun $(cat results/status/rerun.txt)
# Raise `runtime`/`mem_mb` for slow methods with `method_resources` in the
# study first. (`--rerun-triggers mtime` keeps finished fits whose resources
# changed from being rerun.)


def _fit_state(path, log):
    if not os.path.exists(path):
        return ("started", "") if os.path.exists(log) else ("missing", "")
    try:
        with open(path) as f:
            info = json.load(f)
    except (OSError, ValueError) as err:
        return "failed", f"unreadable fit.json: {err}"
    err = info.get("error")
    if not err:
        return "done", ""
    msg = " ".join(str(err).split())[:300]
    return ("timeout" if "time limit" in msg else "failed"), msg


rule status:
    localrule: True
    run:
        states = ("done", "timeout", "failed", "started", "missing")
        rows = []
        print(f"\n{'study':18s} {'fits':>6s} " + " ".join(f"{s:>8s}" for s in states))
        for study in STUDIES_TO_RUN:
            count = dict.fromkeys(states, 0)
            for scen, rep, m in fits(study):
                path = f"results/fits/{study}/{scen}/rep{rep}/{m}/fit.json"
                log = f"logs/fit/{study}/{scen}/rep{rep}/{m}.log"
                state, msg = _fit_state(path, log)
                count[state] += 1
                if state != "done":
                    rows.append((study, scen, rep, m, state,
                                 study_resources(study, "runtime", 120, m, scen),
                                 study_resources(study, "mem_mb", 8000, m, scen),
                                 log, msg, path))
            total = sum(count.values())
            print(f"{study:18s} {total:6d} " + " ".join(f"{count[s]:8d}" for s in states))
        os.makedirs("results/status", exist_ok=True)
        with open("results/status/unfinished.tsv", "w") as f:
            f.write("study\tscenario\trep\tmethod\tstate\truntime_min\tmem_mb\tlog\tmessage\n")
            for r in rows:
                f.write("\t".join(str(x) for x in r[:-1]) + "\n")
        with open("results/status/rerun.txt", "w") as f:
            f.write("".join(r[-1] + "\n" for r in rows if r[4] in ("timeout", "failed")))
        if rows:
            print("\nUnfinished fits by method:")
            bym = {}
            for r in rows:
                bym.setdefault((r[0], r[3], r[4]), []).append(r)
            for (study, m, state), rs in sorted(bym.items()):
                print(f"  {study:18s} {m:20s} {state:8s} {len(rs):4d}   (runtime {rs[0][5]} min, mem {rs[0][6]} MB)")
            print("\nDetails: results/status/unfinished.tsv; timed-out/failed fits to rerun: results/status/rerun.txt")
        else:
            print("\nAll fits are done.")
