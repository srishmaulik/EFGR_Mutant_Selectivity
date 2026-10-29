# Reproducibility check: recomputes headline counts from the frozen CSVs.
import csv, collections
P=list(csv.DictReader(open('pairs_v3c.csv')))
L=list(csv.DictReader(open('egfr_literature_kinetic_tables_v5.csv')))
def armed(r): return r['endpoint_origin']
rep_ic50=[r for r in P if r['endpoint_origin']=='reported IC50']
der_ki=[r for r in P if r['endpoint_origin'].startswith('derived_Ki')]
inf_ki=[r for r in P if r['endpoint_origin'].startswith('reported Ki')]
cov_ic50=[r for r in P if r['endpoint_origin'].startswith('reported IC50, covalent')]
ss=[r for r in P if r['atp_annotated_screen_status']=='screen_surviving_structure_level_only']
wf=[r for r in rep_ic50 if r['atp_annotated_screen_status']=='warhead_flagged_exclude_pending_review']
print('reported IC50 armed:', len(rep_ic50), '(174 expected)')
print('derived Ki:', len(der_ki), '(24) | inferred Ki:', len(inf_ki), '(1) | covalent IC50:', len(cov_ic50), '(1)')
print('warhead-flagged among reported IC50:', len(wf), '(164 expected)')
print('screen-surviving:', len(ss), '(10)')
enz=[r for r in L if r['row_type']=='inhibition' and r['measure']=='IC50']
def cls(r):
    if r['relation']=='=' : return 'numeric'
    if r['relation']=='n.d.': return 'nd'
    return 'censored_or_approx'
for src in ['Zhao','Melis','Beyett']:
    sub=[r for r in enz if r['source'].startswith(src)]
    print(src, collections.Counter(cls(r) for r in sub))
# numeric-numeric WT-anchored pairs
groups=collections.defaultdict(dict)
for r in enz:
    cond=r['note'].split(';')[0] if r['note'] else ''
    groups[(r['source'],r['table'],cond,r['compound'])][r['variant']]=(r['relation'],r['value'])
tot=0
for (src,tbl,cond,comp),vs in groups.items():
    wts=[v for v in vs if v.upper() in ('WT','WILD-TYPE','WILD TYPE')]
    if not wts: continue
    if vs[wts[0]][0]!='=': continue
    tot+=sum(1 for v in vs if v not in wts and vs[v][0]=='=')
print('numeric-numeric WT-anchored literature pairs:', tot, '(114 expected)')
