"""Reproduce v2 ICEBERG sensitivity analyses from anonymized frequencies."""
import argparse, csv, hashlib, json
import numpy as np
from study import CACHE, OUT, win
from compare import finite
from summarize import write, report


def decisions(m):
    a, b = m[:, :2].T
    t = m[:, 2:].mean(1)
    return np.column_stack([win(a), win(-b), win(a-t), win(t-b)])


def export():
    rows = []
    audit = json.loads((OUT/'gpu_provenance.json').read_text())
    for lab in 'AB':
        gpu = np.load(CACHE/'gpu-v2'/f'{lab}_ice.npy', allow_pickle=False)
        cpu = np.load(CACHE/f'{lab}_ice_cpu.npy', allow_pickle=False)[:1024]
        ov = np.load(CACHE/f'{lab}_overlap.npy', allow_pickle=False)
        assert len(gpu) == len(ov) and len(cpu) == 1024
        assert finite(gpu).all() and finite(cpu).all()
        print(lab, 'v1 CPU digest match',
              hashlib.sha256(cpu.astype('<f8').tobytes()).hexdigest() == audit['cpu_sha256'][lab])
        g, c = decisions(gpu), decisions(cpu)
        for name, sl in [('original', slice(0, 1024)), ('additional', slice(1024, None))]:
            part = g[sl]
            # Per-pair accuracy in quarter-credit units. Retain disagreements
            # separately because equal pair scores can hide opposite decisions.
            stats = dict(gpu_raw=2*part[:, :2].sum(1), gpu_centered=2*part[:, 2:].sum(1))
            if name == 'original':
                stats.update(cpu_raw=2*c[:, :2].sum(1), cpu_centered=2*c[:, 2:].sum(1),
                             raw_disagreements=(part[:, :2] != c[:, :2]).sum(1),
                             centered_disagreements=(part[:, 2:] != c[:, 2:]).sum(1))
            x = np.column_stack([ov[sl], *stats.values()])
            assert np.array_equal(x, np.rint(x))
            unique, counts = np.unique(x.astype(int), axis=0, return_counts=True)
            for values, count in zip(unique, counts):
                rows.append(dict(panel=lab, sample=name, overlap=values[0], count=count,
                                 **dict(zip(stats, values[1:]))))
    write('runtime_counts', rows)


def replay():
    with (OUT/'runtime_counts.csv').open() as f:
        dist = list(csv.DictReader(f))
    with (OUT/'frozen.csv').open() as f:
        primary = {(r['panel'],r['arm']):r for r in csv.DictReader(f) if r['measure']=='change'}
    results = []
    for lab in 'AB':
        for clean in (False, True):
            gain = []
            for section in ['original','additional']:
                subset = [r for r in dist if r['panel']==lab and r['sample']==section
                          and (not clean or int(r['overlap'])==0)]
                counts = [int(r['count']) for r in subset]
                def expand(k, scale=4):
                    return np.repeat([int(r[k]) for r in subset], counts)/scale
                raw, adj = expand('gpu_raw'), expand('gpu_centered')
                stats = dict(raw=raw, corrected=adj, change=adj-raw)
                gain.extend(adj-raw)
                if section=='original':
                    u,v = expand('cpu_raw'), expand('cpu_centered')
                    stats.update(cpu_raw=u, cpu_corrected=v, cpu_change=v-u,
                                 gain_difference=(adj-raw)-(v-u),
                                 raw_agreement=1-expand('raw_disagreements',2),
                                 centered_agreement=1-expand('centered_disagreements',2))
                arm = section+('_screened' if clean else '')
                report(results, lab, arm, stats)
            ref = primary[lab, 'common_screened_ice' if clean else 'common_ice']
            assert len(gain)==int(ref['n']) and abs(np.mean(gain)-float(ref['estimate']))<1e-10
    write('runtime', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', action='store_true', help='Regenerate the counts from both inference runs')
    if parser.parse_args().export:
        export()
    replay()
