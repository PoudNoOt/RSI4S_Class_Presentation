"""Bounded public data summaries and reproducible Q sampling for MAT_05."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
import random

from benchmarks.naturebench_active.common import connect, digest


def structure(inputs):
    radii = [float(c["radius"]) for c in inputs["input"]["constraints"]]
    if not radii or any(not math.isfinite(r) or r <= prev for prev, r in zip([0] + radii, radii)):
        raise ValueError("Invalid radius")
    concentrations = [(element, float(value)) for layer in inputs["dopant_concentration"]
                      for element, value in layer.items()]
    if any(not math.isfinite(v) or not 0 <= v <= 1 for _, v in concentrations):
        raise ValueError("Invalid concentration")
    species = "+".join(sorted({e for e, v in concentrations if v > 0})) or "none"
    return len(radii), species, radii, concentrations


def target(label):
    x, y = label["wavelength_spectrum_x"], label["wavelength_spectrum_y"]
    if not x or len(x) != len(y) or any(not math.isfinite(v) for v in x + y):
        raise ValueError("Invalid spectrum")
    return math.log10(100 + sum(v for w, v in zip(x, y) if 300 < abs(w) < 450))


def profile(pool):
    groups = defaultdict(Counter)
    issues = Counter()
    ranges = defaultdict(list)
    seen = set()
    with closing(connect(pool)) as db:
        # Do not load any validation spectra or unrevealed labels.
        rows = db.execute("""SELECT role, inputs, CASE WHEN role='train' AND acquired=1 THEN label END,
                             acquired FROM samples ORDER BY sample_id""")
        for role, raw, label, acquired in rows:
            split = role if acquired else "pool"
            if raw in seen:
                issues["duplicate_inputs"] += 1
            seen.add(raw)
            try:
                n, elements, radii, conc = structure(json.loads(raw))
                groups[split][f"{n}:{elements}"] += 1
                ranges[split + ".outer_radius"].append(radii[-1])
                for e, v in conc:
                    ranges[split + "." + e].append(v)
            except (ValueError, KeyError, AttributeError, TypeError, OverflowError):
                issues[split + ".invalid_structure"] += 1
            if split == "train":
                try:
                    ranges["train.target"].append(target(json.loads(label)))
                except (ValueError, KeyError, TypeError, OverflowError):
                    issues["invalid_spectrum"] += 1
    return dict(by_regions_and_elements={k: dict(v) for k, v in groups.items()},
                uncovered=sorted(groups["pool"].keys() - groups["train"].keys()),
                ranges={k: dict(count=len(v), minimum=min(v), mean=sum(v)/len(v), maximum=max(v))
                        for k, v in ranges.items()}, issues=dict(issues))


def select_batch(pool, request, allowance):
    method = request["method"]
    seed = request.get("seed", 0)
    rng = random.Random(seed)
    with closing(connect(pool)) as db:
        rows = db.execute("""SELECT sample_id,inputs FROM samples WHERE split='Q' AND acquired=0
                            AND group_id NOT IN (SELECT group_id FROM samples WHERE role='val')
                            ORDER BY sample_id""")
        buckets = defaultdict(list)
        for sid, raw in rows:
            n, elements, *_ = structure(json.loads(raw))
            if request.get("regions") and n not in request["regions"]:
                continue
            if request.get("element") and request["element"] not in elements.split("+"):
                continue
            buckets[(n, elements)].append(sid)
    all_ids = [sid for members in buckets.values() for sid in members]
    ids = request.get("sample_ids", [])
    count = request.get("count", len(ids))
    if type(count) is not int or not 0 < count <= min(len(all_ids), allowance):
        raise ValueError(f"Choose 1..{min(len(all_ids), allowance)} eligible Q samples")
    if method == "exact":
        if len(set(ids)) != count or len(ids) != count or not set(ids) <= set(all_ids):
            raise ValueError("Supply unique, eligible, unacquired Q IDs")
    elif method == "random":
        ids = rng.sample(all_ids, count)
    elif method == "stratified":
        groups = list(buckets.values())
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
        ids = []
        while len(ids) < count:
            for group in groups:
                if group:
                    ids.append(group.pop())
                if len(ids) == count:
                    break
    else:
        raise ValueError("Use exact, random or stratified")
    return ids, dict(method=method, seed=seed, selected_sha256=digest(ids), count=count)


def grouped_errors(records, predictions):
    """Aggregate only. Keep validation sample IDs and individual residuals private."""
    values = {p["sample_id"]: float(p["prediction"]["target"]) for p in predictions}
    errors = defaultdict(list)
    for row in records:
        n, elements, *_ = structure(row["inputs"])
        residual = values[row["sample_id"]] - target(row["label"])
        for key in (f"regions={n}", f"elements={elements}"):
            errors[key].append(residual)
    return {k: dict(count=len(v), mse_x1000=1000 * sum(x*x for x in v)/len(v), bias=sum(v)/len(v))
            for k, v in errors.items() if len(v) >= 3}
