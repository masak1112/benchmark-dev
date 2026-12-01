"""S41b baseline v2 task list (brief 2026-11-23_aurora_bing-baseline-v2.md): plain UC-S2S V2, Bing's tip script flags
(nvidia_brev_infer_full.sh @ 78795b4: --blend 1.0 --feedback base --base_latent si --mc_dropout on --inference_steps 45), her yaml
exp16_nvidia_v3_full.yaml section S2S, corrected inputs aurora_bundle_v6/h5data, independent seeds per start:
--seed_offset N, N = 1 + (0-based row index of the start in starts.csv, all 404 rows counted even when excluded).
One task = one (start, member) on one tile (batch_idx 0 -> seed = 100000*N + member). Same task-farm / tile-script layout as bing_hc_tasks.py.
"""
import argparse, csv, json, subprocess
from datetime import datetime, timedelta
from pathlib import Path

R = Path("/lus/flare/projects/S2Storm/s2storm")
UP = R / "runs/bing/ext/S2S_prod_78795b4"
H = R / "runs/bing/hc_v2"


def h5name(t):
    return f"{t.year}_{((t - datetime(t.year, 1, 1)).days * 4 + t.hour // 6):04d}.h5"


def ost(p):
    r = subprocess.run(["lfs", "getstripe", "-i", str(p)], stdout=subprocess.PIPE, universal_newlines=True)
    try:
        return int(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return -1


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--members", type=int, default=30)
    p.add_argument("--only", nargs="*", default=None, help="start dates (smoke test)")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--data_dir", default=str(R / "aurora_bundle_v6/h5data"))
    p.add_argument("--hc_root", default=str(H))
    p.add_argument("--ckpt", default="/dev/shm/s41b/checkpoints_plain")
    p.add_argument("--bad_osts", type=int, nargs="*", default=[9, 13])
    p.add_argument("--tag", default="S41b_plain")
    p.add_argument("--est_s", type=float, default=1100.0)
    p.add_argument("--pin", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows = [r["start"] for r in csv.DictReader(open(R / "runs/bing/starts/starts.csv"))]
    idx = {s: i + 1 for i, s in enumerate(rows)}
    starts = sorted(s for s in rows if s not in set(a.exclude) and (a.only is None or s in a.only))
    bad, problems = set(a.bad_osts), []
    for s in starts:
        t = datetime.strptime(s, "%Y-%m-%d")
        for k in range(46):
            f = Path(a.data_dir) / h5name(t + timedelta(days=k))
            if not f.exists():
                problems.append(f"missing {f.name} (start {s})")
            elif ost(f) in bad:
                problems.append(f"bad OST {f.name} (start {s})")
    if problems:
        print("\n".join(sorted(set(problems))))
        raise SystemExit(f"{len(set(problems))} input problems; nothing written")
    good = [k for k in range(160) if k not in bad]
    tasks, ki = [], 0
    for s in starts:
        run = f"{a.tag}_{s.replace('-', '')}"
        pred = Path(a.hc_root) / "plain/S2S" / run / "predictions"
        if a.pin and not pred.exists():
            for d in (Path(a.hc_root) / "plain/S2S" / run, pred):
                d.mkdir(parents=True, exist_ok=True)
                subprocess.run(["lfs", "setstripe", "-c", "1", "-i", str(good[ki % len(good)]), str(d)], check=True)
            ki += 7
        for mem in range(a.members):
            tid = f"{run}_m{mem:02d}"
            cmd = (f"S2STORM_MEMBER_SHARD={mem}/{a.members} python -m s2storm.models.ucs2s_xpu --mode dsi "
                   f"--out $S2STORM_STATE/{tid}.json -- --run_name {run} --init_dates {s} --save_mode hindcast "
                   f"--full_members {' '.join(str(i) for i in range(a.members))} --yaml {UP}/v2.0/config/exp16_nvidia_v3_full.yaml --section S2S "
                   f"--base_ckpt_rel loaded/3_base_full_state_rollout_finetuned/rollout_ckpt_1000.tar "
                   f"--pp_ckpt_rel loaded/4_postprocess_si/pp_si_ckpt_10800.tar --ckpt_dir {a.ckpt} --data_dir {a.data_dir} "
                   f"--out_root {Path(a.hc_root) / 'plain'} --timing_json $S2STORM_STATE/timing/{tid} --seed_offset {idx[s]} "
                   f"-- --num_members {a.members} --inference_steps 45 --blend 1.0 --feedback base --base_latent si --mc_dropout on")
            tasks.append(dict(id=tid, model="plain", start=s, member=mem, seed_offset=idx[s], cmd=cmd, est_s=a.est_s))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(f"{len(tasks)} tasks, {len(starts)} starts x {a.members} members -> {a.out}")


if __name__ == "__main__":
    main()
