"""Predeclared ablations. Fit on train; choose beta on calibration; report test once."""
import json,pickle
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from ranking import make_features,metrics,residual_scores

def fit(features,labels,out,seed=20261025):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_parquet(features);lab=pd.read_parquet(labels)
    assert lab.molecule_id.is_unique and lab.true_key.is_unique
    assert set(raw.molecule_id)==set(lab.molecule_id)
    f=raw.merge(lab,on='molecule_id',validate='many_to_one').sort_values(['molecule_id','baseline_rank'],kind='stable').reset_index(drop=True)
    assert f.processed.all() and f.neural_ok.all(),'Incomplete neural features: inspect checkpoint; do not silently compare different cohorts'
    f['label']=f.metric_key.eq(f.true_key).astype(int)
    assert f.groupby('molecule_id').label.sum().max()<=1
    assert set(lab.role)=={'train','calibration','test'}
    X=make_features(f);train=f.role.eq('train')&f.groupby('molecule_id').label.transform('max').astype(bool)
    cal=f.role.eq('calibration');test=f.role.eq('test')
    assert f.loc[train,'molecule_id'].nunique()>=30,'Too few training queries with gold candidate'
    scores={'baseline':-f.baseline_rank.to_numpy(dtype=float)}
    for src in ['main','prefusion','engine2','pubchem']:
        scores[src+'_only']=np.where(f[src+'_rank']>0,-f[src+'_rank'],-10000-f.baseline_rank)
    scores['neural_only']=f.neural_score.to_numpy()
    y=f.loc[train,'label'];counts=f.loc[train].groupby('molecule_id').label.transform('count')
    w=np.where(y.eq(1),.5,.5/np.maximum(counts-1,1));w=w/w.mean()
    trials=[];choices={};feature_sets={'combiner_all':list(X),'combiner_no_neural':[c for c in X if 'neural' not in c]}
    with threadpool_limits(limits=2):
        for name,cols in feature_sets.items():
            m=HistGradientBoostingClassifier(max_iter=150,learning_rate=.04,max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=10,early_stopping=False,random_state=seed)
            m.fit(X.loc[train,cols],y,sample_weight=w);p=m.predict_proba(X[cols])[:,1]
            options=[]
            for beta in [0.,.05,.1,.2,.4,.8]:
                s=residual_scores(f,p,beta);g=f.loc[cal].copy();g['prediction']=s[cal.to_numpy()]
                value=float(metrics(g).mrr25.mean());options.append((value,-beta,beta))
                trials.append(dict(method=name,beta=beta,calibration_mrr25=value))
            beta=max(options)[2];choices[name]=beta;scores[name]=residual_scores(f,p,beta)
            with open(out/(name+'.pkl'),'wb') as h:pickle.dump(dict(model=m,features=cols,beta=beta,experimental_only=True,sklearn_version=sklearn.__version__),h)
    rows=[];per=[]
    for method,score in scores.items():
        f['score_'+method]=score
        for role in ['calibration','test']:
            g=f.loc[f.role.eq(role)].copy();g['prediction']=score[f.role.eq(role).to_numpy()]
            v=metrics(g);v['method']=method;v['role']=role;per.append(v)
            rows.append(dict(method=method,role=role,n=len(v),mrr25=float(v.mrr25.mean()),top1=float(v.top1.mean()),candidate_recall25=float(v.candidate_recall.mean()),beta=choices.get(method)))
    summary=pd.DataFrame(rows);per=pd.concat(per,ignore_index=True)
    piv=per[per.role.eq('test')].pivot(index='molecule_id',columns='method',values='mrr25')
    comparisons=[];rng=np.random.default_rng(seed)
    for method,reference in [(k,'baseline') for k in scores if k!='baseline']+[('combiner_all','main_only'),('combiner_no_neural','main_only'),('combiner_all','combiner_no_neural')]:
        delta=(piv[method]-piv[reference]).to_numpy()
        boot=rng.choice(delta,size=(5000,len(delta)),replace=True).mean(axis=1)
        comparisons.append(dict(method=method,reference=reference,n=len(delta),delta_mrr25=float(delta.mean()),ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975)),wins=int((delta>1e-12).sum()),losses=int((delta < -1e-12).sum()),ties=int((abs(delta)<=1e-12).sum())))
    coverage=[]
    for role,g in f.groupby('role'):
        gold=g[g.label.eq(1)];n=g.molecule_id.nunique()
        for src in ['main','prefusion','engine2','pubchem']:
            coverage.append(dict(role=role,source=src,queries=n,gold_in_final25=len(gold),gold_with_source_rank=int(gold[src+'_rank'].gt(0).sum()),gold_source_rank1=int(gold[src+'_rank'].eq(1).sum()),scope='source evidence for candidates retained in final25, NOT full source retrieval recall'))
    report=dict(status='complete',submission_generated=False,split_counts=lab.role.value_counts().to_dict(),selected_beta=choices,train_queries_with_gold=int(f.loc[train,'molecule_id'].nunique()),baseline_source='pinned candidate-aware 0.465 pipeline',candidate_policy='same final25 for every ranking; no rank26-60 promotion added',catalogue_policy='original competition structure catalogue; heldout reference spectra excluded',limitations=['Public-model pretraining overlap remains unknown; this is not leakage-free ensemble validation.','30-query test is exploratory; do not choose a submission from its winner.','Public leaderboard improvement is not predicted by these scores.','No-neural comparison removes all neural feature columns, including interactions.'])
    summary.to_csv(out/'ranking_summary.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'source_coverage.csv',index=False)
    pd.DataFrame(trials).to_csv(out/'calibration_grid.csv',index=False)
    per.to_csv(out/'per_query_results.csv',index=False)
    f.to_parquet(out/'labelled_candidate_scores.parquet',index=False)
    (out/'feature_schema.json').write_text(json.dumps(feature_sets,indent=2))
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(summary.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False))
    return report
