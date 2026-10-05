"""Frozen-relation, date-level permutation evidence (nominal, not selective p-values)."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import math
import numpy as np

POLICY={'version':'positive-delivery-union-p-v1','delivery_rule':'positive_direction',
        'alpha':0.10,'draws':4095,'seed':271848,'exact_limit':4096}


def _assignments(labels,limit):
    counts=Counter(labels);ways=1;seen=0
    for count in counts.values():
        ways*=math.comb(seen+count,count);seen+=count
        if ways>limit: return None
    out=[];keys=sorted(counts);row=[]
    def visit():
        if len(row)==len(labels): out.append(row.copy());return
        for key in keys:
            if counts[key]:
                counts[key]-=1;row.append(key);visit();row.pop();counts[key]+=1
    visit()
    return np.asarray(out,dtype=np.float64)


@lru_cache(maxsize=8)
def _bank(labels,draws,seed,exact_limit):
    samples=_assignments(labels,exact_limit)
    exact=samples is not None
    if samples is None:
        rng=np.random.default_rng(seed)
        samples=np.asarray([rng.permutation(labels) for _ in range(draws)])
    return samples,exact


@lru_cache(maxsize=8192)
def _test(labels,edges,draws,seed,exact_limit):
    # Edges are ordered (predicted higher stress, predicted lower stress).
    # PMData stress 1 is higher than 5. Missing/conflicting pairs have no edge.
    m=len(edges)
    if not m:
        return {'p_value':1.0,'signed_significance':0.0,'net_wins':0,
                'method':'no_declaration','permutations':0,'standard_error':None,
                'declared_days':0,'informative_days':0,'degree_effective_days':0.0}
    left=np.asarray([a for a,b in edges]);right=np.asarray([b for a,b in edges])
    y=np.asarray(labels);z=np.sign(y[right]-y[left]);observed=int(z.sum())
    degree=np.bincount(np.r_[left,right],minlength=len(labels))
    samples,exact=_bank(labels,draws,seed,exact_limit)
    null=np.zeros(len(samples),dtype=np.int32)
    # Bounded memory: do not materialize draws x all possible date pairs.
    for offset in range(0,m,256):
        null+=np.sign(samples[:,right[offset:offset+256]]-samples[:,left[offset:offset+256]]).sum(axis=1).astype(np.int32)
    def probability(tail): return tail/len(null) if exact else (tail+1)/(len(null)+1)
    p=probability(int(np.count_nonzero(null>=observed)))
    reverse_p=probability(int(np.count_nonzero(null<=observed)))
    two_sided=probability(int(np.count_nonzero(np.abs(null)>=abs(observed))))
    # Admission ALWAYS tests the predeclared direction (upper tail). A negative
    # score uses the reverse tail only to penalize stronger contrary evidence;
    # it cannot reverse/admit a card or change its scientific declaration.
    strength=math.copysign(-math.log10(p if observed>0 else reverse_p),observed) if observed else 0.0
    return {'p_value':p,'reverse_p_value':reverse_p,'two_sided_p_value':two_sided,'signed_significance':strength,'net_wins':observed,
            'method':'exact_date_permutation' if exact else 'fixed_bank_monte_carlo_date_permutation',
            'permutations':len(null),'p_resolution':1/len(null) if exact else 1/(len(null)+1),
            'standard_error':float(np.std(null,ddof=0)/(2*m)),
            'declared_days':int(np.count_nonzero(degree)),
            'informative_days':len(set(left[z!=0])|set(right[z!=0])),
            'degree_effective_days':float((2*m)**2/np.square(degree.astype(float)).sum())}


def test_relation(cases, edges, policy=None):
    policy={**POLICY,**(policy or {})}
    positions={c['id']:i for i,c in enumerate(cases)}
    edge_index=tuple(sorted((positions[a],positions[b]) for a,b in edges))
    result=dict(_test(tuple(float(c['label']) for c in cases),edge_index,
                      policy['draws'],policy['seed'],policy['exact_limit']))
    result.update(alpha=policy['alpha'],passes=result['net_wins']>0 and result['p_value']<=policy['alpha'],
        delivery_eligible=result['net_wins']>0,
        delivery_rule='positive_direction',
        semantics='p=P(D_permuted>=D_observed) tests the predeclared direction. Delivery requires positive empirical direction only, with no single-card p cutoff. passes/alpha describe nominal significance, NOT delivery. Positive S=-log10(p); negative S=log10(reverse-tail p), zero D gives S=0. V displays the same signed evidence for the deliverable subtree union; optimization minimizes its original one-sided p directly. Reverse evidence is never silently relabeled. Date-level fixed relation, ties retained; nominal development evidence, not adaptive-search corrected.',
        degree_effective_days_meaning='Kish effective date incidence, a structural diagnostic; the permutation test itself preserves all shared-date dependence.')
    return result


def relation(graph, cases, values, node_ids):
    from .contrast_cards import reached
    edges=set();origins={};members={}
    for nid in node_ids:
        node=graph.node(nid);comp=node['card']['comparisons'][0]
        groups={c['id']:reached(node['card'],values[c['id']]) for c in graph.scope_cases(nid,cases,values)}
        members[nid]=groups
        high=[i for i,g in groups.items() if comp['higher'] in g]
        low=[i for i,g in groups.items() if comp['lower'] in g]
        for a in high:
            for b in low:
                if a==b: continue
                edges.add((a,b));origins.setdefault((a,b),set()).add(nid)
    conflicts={e for e in edges if e[::-1] in edges}
    return {'edges':edges-conflicts,'conflicts':conflicts,'origins':origins,'members':members}


def node_evidence(graph,nid,cases,values,policy):
    domain=graph.scope_cases(nid,cases,values)
    rel=relation(graph,domain,values,[nid])
    return test_relation(domain,rel['edges'],policy)
