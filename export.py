"""Run with the main checkout path to refresh the public snapshot."""
import json,sys,shutil,ast
from pathlib import Path
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'src'))
from skin_lesion_risk.demo import data_loader as d
def rows(df): return json.loads(df.to_json(orient='records',double_precision=15))
data={}
for item in ast.parse((root/'demo/explorer.py').read_text()).body:
    if isinstance(item,ast.Assign) and isinstance(item.targets[0],ast.Name) and item.targets[0].id in ('names','notes','metrics'):
        data[item.targets[0].id]=eval(compile(ast.Expression(item.value),'demo','eval'),{'__builtins__':{},'M4':'m4_multimodal_fusion','M5':'m5_lgke_gnn'})
results=d.load_main_results(root)
for k in data['names']:
    df=results[results.model_name==k].sort_values('fold')
    assert len(df)==5
    data[k]=rows(df)
df=df.assign(fnr=1-df.sensitivity)
ab=rows(d.load_graph_ablation(root)[['variant','n_folds','pauc_tpr80','auprc','fnr']])
ab.append(dict(variant='full',n_folds=5,**{k:f'{df[k].mean():.4f} ± {df[k].std():.4f}' for k in ['pauc_tpr80','auprc','fnr']}))
data['ab']=ab
data['groups']=rows(d.load_fairness(root).drop(columns='notes'))
data['pad']=[dict(zip(t.metric,t['mean'])) for t in (d.load_pad_zeroshot(root),d.load_pad_finetune(root))]
data['splits']=rows(d.load_split_stats(root))
samples=d.load_all_sample_models(root)
data['thresholds']={k:v['metrics']['thresholds'] for k,v in samples.items()}
data['cases']={}
for k,v in samples.items():
    for row in v['predictions'].itertuples():
        case=data['cases'].setdefault(row.sample_id,dict(label=int(row.label)))
        assert case['label']==row.label
        case[k]=row.score
assert len(data['cases'])==100 and all(len(v)==4 for v in data['cases'].values())
Path('snapshot.js').write_text('const D='+json.dumps(data,allow_nan=False,ensure_ascii=False)+';')
shutil.copyfile(root/'demo/architecture.svg','architecture.svg')
