# Scenarios, methods and the list of fits, built from the configuration.

STUDIES = config["studies"]
STUDIES_TO_RUN = config.get("studies_to_run", list(STUDIES))
for _s in STUDIES_TO_RUN:
    if _s not in STUDIES:
        raise ValueError(f"studies_to_run: unknown study {_s!r}")


def _fmt(v):
    return str(v).replace(".", "p").replace("-", "m")


def scenarios(study):
    """Scenario name -> simulation parameters for a study."""
    st = STUDIES[study]
    base = dict(config["simulation_defaults"])
    base.update(st.get("fixed", {}))
    grid = st.get("grid", {})
    if not grid:
        return {"base": base}
    keys = sorted(grid)
    out = {}
    for combo in itertools.product(*(grid[k] for k in keys)):
        p = dict(base)
        p.update(dict(zip(keys, combo)))
        name = "__".join(f"{k}-{_fmt(v)}" for k, v in zip(keys, combo))
        out[name] = p
    return out


SCENARIOS = {s: scenarios(s) for s in STUDIES}


def method_spec(name):
    m = dict(config["methods"][name])
    m["name"] = name
    return m


def applies(method, params):
    """Is the method run in this scenario?"""
    m = config["methods"][method]
    if "max_n_env" in m and params["n_env"] > m["max_n_env"]:
        return False
    if m["model"] in ("am", "gblup") and params["n_env"] != 1:
        return False
    if m["model"] not in ("am", "gblup", "mt") and params["n_env"] == 1:
        return False
    if m["model"] == "latent" and params["n_env"] < 2 * (m.get("order", 2) + 1):
        return False
    return True


# fits that would need more memory than this (MB) are left out
MAX_MEM_MB = config.get("max_mem_mb")


def fits_in_memory(study, scenario, method):
    return MAX_MEM_MB is None or \
        study_resources(study, "mem_mb", 8000, method, scenario) <= MAX_MEM_MB


def fit_mem_mb(study, scenario, method, attempt):
    """Memory of a fit job: doubled on every retry (an out-of-memory kill by
    Slurm), but never above `max_mem_mb`."""
    mem = study_resources(study, "mem_mb", 8000, method, scenario) * 2 ** (attempt - 1)
    return mem if MAX_MEM_MB is None else min(mem, MAX_MEM_MB)


def fits(study):
    """All (scenario, rep, method) of a study."""
    st = STUDIES[study]
    out = []
    for scen, p in SCENARIOS[study].items():
        for rep in range(1, st["replicates"] + 1):
            for m in st["methods"]:
                if applies(m, p) and fits_in_memory(study, scen, m):
                    out.append((scen, rep, m))
    return out


def fit_outputs(study):
    return [f"results/fits/{study}/{scen}/rep{rep}/{m}/fit.json" for scen, rep, m in fits(study)]


def study_resources(study, key, default, method=None, scenario=None):
    """Resource of a fit job: the study's `method_resources` for the method
    (its `scenarios` entry whose name is part of the scenario's name first),
    else the study's `resources`, else `default`."""
    st = STUDIES[study]
    if method is not None:
        mr = st.get("method_resources", {}).get(method, {})
        if scenario is not None:
            for pattern, sr in mr.get("scenarios", {}).items():
                if pattern in scenario and key in sr:
                    return sr[key]
        if key in mr:
            return mr[key]
    return st.get("resources", {}).get(key, default)


wildcard_constraints:
    study="[A-Za-z0-9_]+",
    scenario="[A-Za-z0-9_.-]+",
    rep="[0-9]+",
    method="[A-Za-z0-9_]+",
