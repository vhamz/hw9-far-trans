"""Independent metric oracle, exact-tie envelope and as-of/ablation checks."""
import sys,json,math,csv,hashlib,collections,itertools
from pathlib import Path
from statistics import mean
from experiment import ROOT,fixture,tie_prompt,parse_indices

def independent_ndcg(ids,relevant):
 if not relevant:return 0.
 return sum(1/math.log2(rank+1) for rank,item in enumerate(ids[:10],1) if item in relevant)/sum(1/math.log2(rank+1) for rank in range(1,min(10,len(relevant))+1))
def main():
 args,bundle,protocol,jobs,orders,rules,scores,prep=fixture();starter,assets,history,truth,contexts,baseline,events,pop,manifest=bundle
 byuser=collections.defaultdict(list)
 for job in jobs:byuser[job['user_id']].append(job)
 checks={'protocol_hash':protocol['protocol_hash'],'assets':len(assets),'users':len(manifest['users']),'blocks':len(jobs),'users_with_blocks':len(byuser),'bound_uses_future_labels_for_diagnostics_only':True};cases=[];oracle_best={};oracle_worst={}
 for uid in manifest['users']:
  relevant=truth.get(uid,set())&set(assets);best=list(orders[uid]);worst=list(orders[uid]);
  for job in byuser[uid]:
   a,b=job['start'],job['stop'];ids=job['ids']
   best[a:b]=sorted(ids,key=lambda i:(i not in relevant,i));worst[a:b]=sorted(ids,key=lambda i:(i in relevant,i))
   p1=tie_prompt(job,assets,history,events,pop,True);p0=tie_prompt(job,assets,history,events,pop,False)
   full=json.loads(p1.split('\n',1)[1]);ablated=json.loads(p0.split('\n',1)[1]);assert full.pop('user_history') and full==ablated
   assert all(x['timestamp'][:10]<'2021-06-01' for x in full['candidates'])
   for e in events[uid]:assert e[0][:10]<'2021-06-01'
  for variant in [orders[uid],rules[uid],best,worst]:
   assert set(variant)==set(orders[uid]) and len(set(variant))==50
   assert [scores[uid][i] for i in variant]==[scores[uid][i] for i in orders[uid]]
   assert abs(starter.ndcg10(variant,relevant)-independent_ndcg(variant,relevant))<1e-12
  oracle_best[uid]=independent_ndcg(best,relevant);oracle_worst[uid]=independent_ndcg(worst,relevant)
  if oracle_best[uid]>oracle_worst[uid]+1e-12:
   variants={m:ids[:10] for m,ids in {'cbf':orders[uid],'rule':rules[uid],'best':best,'worst':worst}.items()}
   cases.append({'user_alias':f'U{manifest["users"].index(uid)+1:03d}','user_id':uid,'relevant':sorted(relevant),'rankings':variants,'ndcg':{m:independent_ndcg(ids,relevant) for m,ids in variants.items()},'top_ten_titles':{i:assets[i]['assetName'] for i in set(sum(variants.values(),[]))}})
 checks.update(nonempty_users=sum(bool(truth.get(u,set())&set(assets)) for u in manifest['users']),movable_metric_users=len(cases),best_possible_mean=mean(oracle_best.values()),worst_possible_mean=mean(oracle_worst.values()),rule_mean=mean(independent_ndcg(rules[u],truth.get(u,set())) for u in manifest['users']),ablation_only_removes_user_history=True,asof_input_dates_checked=True,cases=cases)
 independent=independent_ndcg(['a','b','c'],{'c','d'});assert abs(independent-(1/math.log2(4))/(1+1/math.log2(3)))<1e-12
 checks['hand_worked_fixture']={'relevance_positions':[3],'relevant_count':2,'DCG':.5,'IDCG':1+1/math.log2(3),'ndcg':independent}
 try:parse_indices('[true,0]',2);raise AssertionError('bool permutation accepted')
 except ValueError:pass
 for text in ['[0,0]','[0,2]','[]']:
  try:parse_indices(text,2);raise AssertionError('invalid permutation accepted')
  except ValueError:pass
 assert parse_indices('```json\n[1,0]\n```',2)==([1,0],True)
 out=ROOT/'evidence';out.mkdir(exist_ok=True)
 (out/'verification_private.json').write_text(json.dumps(checks,indent=2))
 public={k:v for k,v in checks.items() if k!='cases'};public['cases']=[{k:v for k,v in c.items() if k!='user_id'} for c in cases]
 (out/'verification.json').write_text(json.dumps(public,indent=2));print(json.dumps({k:v for k,v in public.items() if k!='cases'},indent=2))
 if (ROOT/'outputs/experiment/metrics.json').exists():
  records=json.loads((ROOT/'outputs/experiment/per_user.json').read_text());preds=collections.defaultdict(list)
  for row in csv.DictReader((ROOT/'outputs/experiment/predictions.csv').open()):preds[(row['user_id'],row['method'])].append(row['ISIN'])
  for record in records:
   uid=record['user_id'];ids=preds[(uid,record['method'])];starter.validate_ranking(ids,contexts[uid]['eligible_asset_ids']);assert len(ids)==10
   expected=independent_ndcg(ids,truth.get(uid,set()));assert abs(expected-record['ndcg_at_10'])<1e-12
   if record['method'] in ['llm_tie','ablation_no_history']:assert oracle_worst[uid]-1e-12<=expected<=oracle_best[uid]+1e-12
  print('All completed experiment per-user predictions verified by independent nDCG and exact-tie bounds.')
if __name__=='__main__':main()
