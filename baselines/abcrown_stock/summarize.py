"""Parse alpha-beta-CROWN logs written by run_stock.sh into results/summary.csv.

Only values that abcrown actually printed/saved are reported; missing values are left empty.
Also extracts the solver/BaB optimizer settings from the "Configurations:" dump printed by
abcrown at start-up into results/bab_optimizer_settings.yaml.
"""
import csv
import os
import pickle
import re
import sys

import yaml

out_dir = sys.argv[1]
device = sys.argv[2] if len(sys.argv) > 2 else ''

RESULT_RE = re.compile(r'^Result: (.*) in ([0-9.]+) seconds')
VISITED_RE = re.compile(r'^(\d+) domains visited')
TIMEOUT_RE = re.compile(r'^Overriding timeout: ([0-9.]+)')


def config_dump(lines):
    """Return the YAML config dump printed after 'Configurations:'."""
    try:
        start = lines.index('Configurations:') + 1
    except ValueError:
        return None
    buf = []
    for line in lines[start:]:
        if line.startswith('/') or line.startswith('Experiments at'):
            break
        buf.append(line)
    return yaml.safe_load('\n'.join(buf))


def category(status, abcrown_time, timeout):
    if status is None:
        return 'error'
    if 'unsafe' in status:
        return 'unsafe'
    if 'unknown' in status:
        if 'timed out' in status or (timeout and abcrown_time is not None
                                     and abcrown_time >= timeout):
            return 'timeout'
        return 'unknown'
    if 'safe' in status:
        return 'verified'
    return 'unknown'


rows = []
dumps = {}
with open(os.path.join(out_dir, 'wall_times.tsv')) as f:
    for line in f:
        row, name, wall, rc = line.rstrip('\n').split('\t')
        log_path = os.path.join(out_dir, name + '.log')
        with open(log_path, errors='replace') as lf:
            lines = lf.read().splitlines()
        status = abcrown_time = timeout = None
        visited_log = None
        mip_refine = False
        for l in lines:
            m = RESULT_RE.match(l)
            if m:
                status, abcrown_time = m.group(1), float(m.group(2))
            m = VISITED_RE.match(l)
            if m:
                visited_log = int(m.group(1))
            m = TIMEOUT_RE.match(l)
            if m:
                timeout = float(m.group(1))
            if l.startswith('Start solving intermediate bounds with MIP'):
                mip_refine = True
        # Authoritative domain count: Logger.bab_ret entries [idx, lb, nodes, time] in the
        # pickled results file (empty if BaB was not entered).
        visited_pkl = None
        pkl_path = os.path.join(out_dir, name + '.out.pkl')
        if os.path.exists(pkl_path):
            try:
                with open(pkl_path, 'rb') as pf:
                    saved = pickle.load(pf)
                if saved.get('bab_ret'):
                    visited_pkl = sum(int(item[2]) for item in saved['bab_ret'])
            except Exception as e:  # pragma: no cover
                print(f'warning: cannot read {pkl_path}: {e!r}')
        dump = config_dump(lines)
        if dump is not None:
            dumps[name] = dump
        net, prop = name.split('__')
        rows.append({
            'csv_row': row,
            'instance': name,
            'network': net,
            'property': prop,
            'device': device,
            'result': category(status, abcrown_time, timeout),
            'abcrown_status': status if status is not None else '',
            'abcrown_time_s': f'{abcrown_time:.2f}' if abcrown_time is not None else '',
            'wall_time_s': f'{float(wall):.2f}',
            'timeout_s': f'{timeout:g}' if timeout is not None else '',
            'mip_refine_ran': mip_refine,
            'bab_domains_visited': (visited_pkl if visited_pkl is not None else
                                    (visited_log if visited_log is not None else '')),
            'exit_code': rc,
        })

summary_path = os.path.join(out_dir, 'summary.csv')
with open(summary_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f'wrote {summary_path}')
for r in rows:
    print(','.join(str(v) for v in r.values()))

# Optimizer / BaB settings actually used (from the printed config dump).
if dumps:
    def pick(d):
        s, b, g = d['solver'], d['bab'], d['general']
        return {
            'general': {k: g[k] for k in ('device', 'seed', 'complete_verifier', 'double_fp',
                                          'deterministic', 'loss_reduction_func')},
            'solver': {
                'bound_prop_method': s['bound_prop_method'],
                'batch_size': s['batch_size'],
                'auto_enlarge_batch_size': s.get('auto_enlarge_batch_size'),
                'early_stop_patience': s['early_stop_patience'],
                'start_save_best': s['start_save_best'],
                'alpha-crown': s['alpha-crown'],
                'beta-crown': s['beta-crown'],
                'mip': {k: s['mip'][k] for k in ('parallel_solvers', 'solver_threads',
                                                 'refine_neuron_timeout',
                                                 'refine_neuron_time_percentage',
                                                 'mip_solver')},
            },
            'bab': {
                'timeout': b['timeout'], 'override_timeout': b['override_timeout'],
                'pruning_in_iteration': b.get('pruning_in_iteration'),
                'cut_enabled': b['cut']['enabled'],
                'branching': {k: b['branching'][k] for k in ('method', 'candidates', 'reduceop')},
            },
        }
    picked = {n: pick(d) for n, d in dumps.items()}
    first = next(iter(picked))
    identical = all(p == picked[first] for p in picked.values())
    settings_path = os.path.join(out_dir, 'bab_optimizer_settings.yaml')
    with open(settings_path, 'w') as f:
        f.write(f'# Extracted from the "Configurations:" dump in {first}.log\n')
        f.write(f'# identical across all {len(picked)} logs: {identical}\n')
        yaml.safe_dump(picked[first], f, sort_keys=False)
    print(f'wrote {settings_path} (identical across logs: {identical})')
