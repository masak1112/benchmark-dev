"""S41b guard (brief baseline-v2): counts only jobs named s2storm_S41b* with id >= FIRST. Cap 400 node-h, stop 380. Charge = nodes x walltime used
(finished + running); worst case adds the requested walltime of queued/running jobs. Used >= stop: qdel queued/running S41b jobs (budget rule), write STOP_S41b.
    guard_v2b.py check <nodes> <walltime_h>   -> exit 1 if worst + new > stop        guard_v2b.py status      guard_v2b.py (watch loop, 120 s)"""
import json, subprocess, sys, time
from pathlib import Path
FIRST, CAP, STOP = 9122877, 400.0, 380.0
D = Path('/lus/flare/projects/S2Storm/s2storm/runs/bing/guard_v2b'); D.mkdir(exist_ok=True)
def hms(s):
    h, m, x = (int(v) for v in s.split(':')); return h + m / 60 + x / 3600
def jobs():
    out = subprocess.run(['qstat', '-x', '-u', 'jhayron'], stdout=subprocess.PIPE, universal_newlines=True).stdout
    ids = [l.split()[0].split('.')[0] for l in out.splitlines() if l[:1].isdigit() and int(l.split()[0].split('.')[0]) >= FIRST]
    if not ids: return []
    J = json.loads(subprocess.run(['qstat', '-xf', '-F', 'json'] + ids, stdout=subprocess.PIPE, universal_newlines=True).stdout or '{}').get('Jobs', {})
    return [dict(id=int(k.split('.')[0]), name=j['Job_Name'], state=j.get('job_state'), nodes=int(j.get('Resource_List', {}).get('nodect', 1)),
                 used_h=hms(j.get('resources_used', {}).get('walltime', '00:00:00')), req_h=hms(j.get('Resource_List', {}).get('walltime', '00:00:00')))
            for k, j in J.items() if j.get('Job_Name', '').startswith('s2storm_S41b')]
def tally(J):
    used = sum(j['nodes'] * j['used_h'] for j in J)
    worst = sum(j['nodes'] * (j['req_h'] if j['state'] in 'QRHE' else j['used_h']) for j in J)
    return used, worst
if __name__ == '__main__':
    J = jobs(); used, worst = tally(J)
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        new = float(sys.argv[2]) * float(sys.argv[3]); ok = worst + new <= STOP
        print(f'S41b: used {used:.1f} worst {worst:.1f} + new {new:.1f} = {worst + new:.1f} vs stop {STOP:.0f} (cap {CAP:.0f}) -> {"OK" if ok else "REFUSE"}')
        sys.exit(0 if ok else 1)
    if len(sys.argv) > 1 and sys.argv[1] == 'status':
        print(f'used {used:.2f} worst {worst:.2f} stop {STOP:.0f} cap {CAP:.0f}')
        for j in sorted(J, key=lambda j: j['id']): print(j)
        sys.exit(0)
    while True:
        J = jobs(); used, worst = tally(J)
        line = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + f' used {used:.1f} worst {worst:.1f} jobs ' + ' '.join(f'{j["id"]}:{j["state"]}:{j["nodes"]}x{j["used_h"]:.2f}' for j in J if j['state'] in 'QRH')
        with open(D / 'guard.log', 'a') as f: f.write(line + '\n')
        if used >= STOP:
            for j in J:
                if j['state'] in 'QRH': subprocess.run(['qdel', str(j['id'])])
            (D / 'STOP_S41b').write_text(line)
        time.sleep(120)
