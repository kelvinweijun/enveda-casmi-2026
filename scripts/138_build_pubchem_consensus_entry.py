"""Package the two-pool promotion check and run tests on its serialized candidate evidence."""
import ast
from importlib import import_module
import inspect
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.pubchem_consensus import PRIOR_WEIGHTS, competing_pool, promotion_votes

pack = import_module('132_build_pubchem_mass_entry')
DEST = ROOT / 'kaggle_pubchem_pool_consensus_531'
SLUG = 'varianceofx/casmi26-pubchem-pool-consensus-531'
WEIGHTS = 'PRIOR_WEIGHTS = ' + repr(PRIOR_WEIGHTS) + '\n\n'


def augment_worker(source):
    worker = pack.value(source,'V17_PATCH')
    old = '    sc = zf + _lam * pop[idx]'
    new = old + """
    if np.isscalar(_lam) and abs(float(_lam) - .15) < 1.e-8 and use_pop:
        diag['competing_pool'] = competing_pool(zf, pop[idx], key, _W['pool_keys'])
"""
    worker = pack.replace_once(worker,old,new) + '\n' + WEIGHTS + inspect.getsource(competing_pool)
    runner = pack.replace_once(pack.value(source,'RUNNER'), ' **extra[mid])',
                               " competing_pool=d.get('competing_pool', {}), **extra[mid])")
    updated = pack.set_value(pack.set_value(source,'V17_PATCH',worker),'RUNNER',runner)
    for body in (worker, runner, updated):
        compile(body,'public-pool-comparison','exec')
    return updated


def augment_gate(source):
    source = pack.replace_once(source,'promotion_audit = []',WEIGHTS + inspect.getsource(promotion_votes)
                               + '\nconsensus_decisions = []\npromotion_audit = []')
    original = '        new_promote = bool((S > S_TAU and pop_top >= POP_TAU) or candidate_rel > 150.0)'
    source = pack.replace_once(source, original, original + """
        before_pool_comparison = new_promote
        competing = {float(weight): item for weight, item in p.get('competing_pool', {}).items()}
        incumbent = keys[0] if len(keys) else None
        new_promote = promotion_votes(S, pop_top, candidate_rel, incumbent, competing)['joint']
        consensus_decisions.append((before_pool_comparison, new_promote))
""")
    source += """
_consensus_audit = dict(
    queries=len(PC),
    compared=sum(bool(p.get('competing_pool')) for p in PC.values()),
    observed_pool=sum(any(ev[0] is not None for ev in p.get('competing_pool', {}).values()) for p in PC.values()),
    eligible=len(consensus_decisions),
    promoted=sum(not a and b for a, b in consensus_decisions),
    retained=sum(a and not b for a, b in consensus_decisions))
Path('/kaggle/working/pubchem_pool_consensus.json').write_text(json.dumps(_consensus_audit))
print('PubChem pool comparison', _consensus_audit, flush=True)
"""
    compile(source,'candidate-promotion-with-pool','exec')
    return source


def verify(prior, rebuilt):
    old, before = pack.fixture(pack.value(''.join(prior['cells'][34]['source']),'V17_PATCH'))
    worker = pack.value(''.join(rebuilt['cells'][34]['source']),'V17_PATCH')
    actual, after = pack.fixture(worker,extra_functions=('competing_pool',),constants={'PRIOR_WEIGHTS':PRIOR_WEIGHTS})
    if old != actual or before['promotion_evidence'] != after['promotion_evidence'] or before['fz_top'] != after['fz_top']:
        raise ValueError('The pool comparison changed the PubChem search order or original evidence')
    receipt = {float(k):v for k,v in json.loads(json.dumps(after['competing_pool'])).items()}
    if set(receipt) != set(PRIOR_WEIGHTS) or any(v[0] != 'CO' for v in receipt.values()):
        raise ValueError('The encoded worker did not select the correct in-pool structure')
    source = ''.join(rebuilt['cells'][43]['source'])
    function = [n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='promotion_votes']
    context = {'PRIOR_WEIGHTS':PRIOR_WEIGHTS}
    exec(compile(ast.Module(body=function,type_ignores=[]),'roundtrip-consensus','exec'),context)
    vote = context['promotion_votes']
    if not vote(2.,5.,151.,'CO',{})['joint'] or vote(2.,5.,151.,'CO',receipt)['joint']:
        raise ValueError('The serialized incumbent confirmation check failed')
    challenger = {w:['low',1.] for w in PRIOR_WEIGHTS}
    weak = {w:[None,1.] for w in PRIOR_WEIGHTS}
    if not vote(5.5,9.,0.,'main',challenger)['joint'] or vote(5.5,9.,0.,'main',weak)['joint']:
        raise ValueError('The serialized challenger check failed')
    # Compare both the lower bound and the observed winner against exhaustive scoring.
    rng = np.random.default_rng(261210)
    for count in (4,48,180):
        z, pop = rng.normal(size=count), rng.uniform(0.,20.,count)
        names = np.arange(count)
        for pool in ({count-1}, set(names[::3]), set()):
            partial = competing_pool(z,pop,names.__getitem__,pool,limit=8)
            for w,(key,bound) in partial.items():
                scores = z + w * pop
                best = max((scores[i] for i in pool), default=-np.inf)
                if (key is not None and not np.isclose(best,bound)) or (key is None and bound + 1.e-9 < best):
                    raise ValueError('Invalid ordering certificate')


if __name__ == '__main__':
    pack.build_entry({34:augment_worker,43:augment_gate},verify,DEST,SLUG,'CASMI26 PubChem Pool Consensus 531')
