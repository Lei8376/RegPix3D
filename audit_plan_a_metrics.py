"""RegPix3D pipeline helpers from audit plan a metrics."""

from project_paths import PROJECT

import ast

FREQUENCY_SOURCE=(PROJECT/'metadata/scannet200_frequency.py')

def splits(path,names):
    tree=ast.parse(path.read_text())
    sets={}
    wanted={f'{k.upper()}_CATS_SCANNET_200':k for k in ('head','common','tail')}
    for n in tree.body:
        if isinstance(n,ast.Assign):
            for v in n.targets:
                if isinstance(v,ast.Name) and v.id in wanted:
                    sets[wanted[v.id]]=set(ast.literal_eval(n.value))
    if len(sets)!=3 or any(a&b for a in sets.values() for b in sets.values() if a is not b):
        raise ValueError('Expected a disjoint Head/Common/Tail mapping')
    if set(names)!=set.union(*sets.values()):
        raise ValueError('Frequency splits must cover the ScanNet200 query set')
    return sets
