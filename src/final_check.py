"""Final cross-check of all completed result files with independent nDCG."""
import json,csv,collections
from experiment import ROOT,fixture
from verify import independent_ndcg

def main():
 args,bundle,protocol,jobs,orders,rules,scores,_=fixture();starter,assets,history,truth,contexts,baseline,events,pop,manifest=bundle
 verified={}
 for folder,ledger in [('baseline','per_user.csv'),('main_official','per_user.csv'),('ablation_official','per_user.csv'),('experiment','per_user.json'),('provided_ranker','per_user.json')]:
  path=ROOT/'outputs'/folder;preds=collections.defaultdict(list)
  for row in csv.DictReader((path/'predictions.csv').open()):preds[(row['user_id'],row['method'])].append(row['ISIN'])
  records=json.loads((path/ledger).read_text()) if ledger.endswith('.json') else list(csv.DictReader((path/ledger).open()))
  for row in records:
   uid=row['user_id'];ids=preds[(uid,row['method'])];assert len(ids)==10 and len(set(ids))==10 and set(ids)<=set(assets)
   assert abs(independent_ndcg(ids,truth.get(uid,set()))-float(row['ndcg_at_10']))<1e-12
  methods={m for u,m in preds};assert all(len([u for u,m in preds if m==method])==100 for method in methods)
  assert json.loads((path/'protocol.json').read_text())==protocol
  verified[folder]={'methods':len(methods),'per_user_metric_records':len(records),'all_users':100,'independent_ndcg_match':True,'exact_protocol_match':True}
 (ROOT/'evidence/final_checks.json').write_text(json.dumps(verified,indent=2));print(json.dumps(verified))
if __name__=='__main__':main()
