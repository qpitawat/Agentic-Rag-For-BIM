import sys, pandas as pd, numpy as np
sys.path.insert(0, 'src')
from bim_rag.evaluation.regrade import regrade
x = pd.read_excel('Results/graph_fallback_eval_20260820_165314.xlsx', 'Results')
x = x[x.Agent.isin(['graph', 'hybrid'])].reset_index(drop=True)
g = regrade(x, workers=8)
g.to_pickle(sys.argv[1])
for a, d in g.groupby('Agent'):
    rs = []
    for r, e in d.groupby('Run'):
        an = e[~e['Must Reject'].astype(bool)]; ng = e[e['Must Reject'].astype(bool)]
        tp, fp, fn = an.TP.sum(), an.FP.sum(), an.FN.sum()
        P = tp/(tp+fp); R = tp/(tp+fn)
        rs.append((P, R, 2*P*R/(P+R), (ng.FP == 0).mean(), e['Correct (LLM)'].sum()))
    print(a, np.array(rs).mean(0).round(4))
