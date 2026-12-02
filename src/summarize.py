"""Build aggregate public evidence and private reproducible case ledgers."""
import csv,json,collections,math,hashlib,time
from pathlib import Path
from statistics import mean
from experiment import ROOT,fixture
from verify import independent_ndcg

def load_jsonl(p):return [json.loads(x) for x in p.read_text().splitlines() if x]
def main():
 args,bundle,protocol,jobs,orders,rules,scores,_=fixture();starter,assets,history,truth,contexts,baseline,events,pop,manifest=bundle
 out=ROOT/'outputs/experiment';metrics=json.loads((out/'metrics.json').read_text());per=json.loads((out/'per_user.json').read_text());ranks=collections.defaultdict(list)
 for r in csv.DictReader((out/'predictions.csv').open()):ranks[(r['user_id'],r['method'])].append(r['ISIN'])
 runtime=json.loads((out/'runtime.json').read_text());summaries={m:json.loads((out/f'{m}_summary.json').read_text()) for m in ['llm_tie','ablation_no_history']}
 violations=[];cases=[];top_change={};fallbacksets={};generations={};completed=True
 for m in ['llm_tie','ablation_no_history']:
  rows=load_jsonl(out/m/'responses.jsonl');gens=load_jsonl(out/m/'generations.jsonl');assert len(rows)==len(gens)==198
  generations[m]=dict(unique_model_calls=sum(not g['cache_hit'] for g in gens),cache_hits=sum(g['cache_hit'] for g in gens),new_generation_seconds=sum(g['response']['seconds'] for g in gens if not g['cache_hit']),new_input_tokens=sum(g['response']['input_tokens'] for g in gens if not g['cache_hit']),new_output_tokens=sum(g['response']['output_tokens'] for g in gens if not g['cache_hit']),budget_exhausted_blocks=sum(g['response']['output_tokens']>=128 for g in gens),valid_blocks=sum(not r['fallback'] for r in rows))
  fallbacksets[m]={r['user_id'] for r in rows if r['fallback']}
  top_change[m]=sum(ranks[(u,m)]!=orders[u][:10] for u in manifest['users'])
  for record,g in zip(rows,gens):
   if record['fallback'] and len(violations)<4:violations.append(dict(method=m,block_size=record['stop']-record['start'],error=record['error'],response_excerpt=g['response']['text'][:250],output_tokens=g['response']['output_tokens']))
 valid_joint=[u for u in manifest['users'] if u not in fallbacksets['llm_tie']|fallbacksets['ablation_no_history'] and u in {j['user_id'] for j in jobs}]
 valid_joint_metrics={m:mean(independent_ndcg(ranks[(u,m)],truth.get(u,set())) for u in valid_joint) if valid_joint else None for m in ['llm_tie','ablation_no_history']}
 oracle=json.loads((ROOT/'evidence/verification_private.json').read_text())
 for case in oracle['cases']:
  uid=case['user_id'];relevant=truth.get(uid,set());info=dict(user_alias=case['user_alias'],relevant_ids=sorted(relevant),relevant_count=len(relevant),history_buy_count=sum(history[uid].values()),distinct_bought_assets=len(history[uid]),rankings={m:ranks[(uid,m)] for m in metrics},metrics={m:independent_ndcg(ranks[(uid,m)],relevant) for m in metrics},fallback_methods=[m for m in fallbacksets if uid in fallbacksets[m]],block_details=[])
  for j,job in enumerate(jobs):
   if job['user_id']!=uid:continue
   detail={k:job[k] for k in ['start','stop','ids','rule','score']};detail['method_outputs']={}
   for m in ['llm_tie','ablation_no_history']:
    rec=load_jsonl(out/m/'responses.jsonl')[j];g=load_jsonl(out/m/'generations.jsonl')[j]
    detail['method_outputs'][m]=dict(raw=g['response']['text'],fallback=rec['fallback'],error=rec['error'])
   info['block_details'].append(detail)
  all_ids=set(sum(info['rankings'].values(),[]))|relevant;info['assets']={i:assets[i] for i in sorted(all_ids)};cases.append(info)
 provided=ROOT/'outputs/provided_ranker'
 if (provided/'metrics.json').exists():
  pm=json.loads((provided/'metrics.json').read_text());pr=load_jsonl(provided/'final_responses.jsonl');metrics['provided_llmrank']=pm['llmrank'];assert pm['candidate_order_first10']==metrics['cbf']
  providedtime=json.loads((provided/'timing.json').read_text());providedmanifest=json.loads((provided/'run_manifest.json').read_text());assert providedmanifest['users']==protocol['users'] and providedmanifest['cutoff']==protocol['cutoff'] and providedmanifest['end_exclusive']==protocol['end_exclusive']
  with (provided/'predictions.csv').open() as f:
   for r in csv.DictReader(f):
    if r['method']=='llmrank':ranks[(r['user_id'],'provided_llmrank')].append(r['ISIN'])
  for case,original in zip(cases,oracle['cases']):
   uid=original['user_id'];ranking=ranks[(uid,'provided_llmrank')];case['rankings']['provided_llmrank']=ranking;case['metrics']['provided_llmrank']=independent_ndcg(ranking,truth.get(uid,set()))
   for isin in ranking:case['assets'][isin]=assets[isin]
  providedinfo=dict(wall_seconds=providedtime['wall_seconds'],invalid_users=sum(x['fallback'] for x in pr),repairs=sum(x['parse_repaired'] for x in pr),context_budget_failures=sum('context budget' in (x['error'] or '') for x in pr),runtime=providedmanifest['runtime'])
 else:completed=False;providedinfo={'status':'running_or_incomplete'}
 official_checks={}
 for folder,method in [('main_official','llm_tie'),('ablation_official','ablation_no_history')]:
  p=ROOT/'outputs'/folder/'metrics.json'
  if p.exists():
   m=json.loads(p.read_text());assert m['protocol_hash']==protocol['protocol_hash'] and m['methods']['custom']==metrics[method];official_checks[folder]=True
 public=dict(status='complete' if completed else 'partial',metrics=metrics,protocol_hash=protocol['protocol_hash'],users=100,nonempty_truth_users=11,eligible_assets=len(assets),tie_blocks=len(jobs),users_with_ties=92,methods=summaries,generation_totals=generations,top10_changed_users=top_change,main_equals_CBF_for_every_user=all(independent_ndcg(ranks[(u,'llm_tie')],truth.get(u,set()))==independent_ndcg(ranks[(u,'cbf')],truth.get(u,set())) for u in manifest['users']),joint_completely_valid_tie_users=len(valid_joint),joint_valid_metrics=valid_joint_metrics,provided=providedinfo,official_starter_rechecks=official_checks,runtime=runtime,failures=violations,examples=cases)
 # Cases contain no customer IDs. Aliases refer to frozen protocol index only.
 (ROOT/'evidence/results.json').write_text(json.dumps(public,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in public.items() if k not in ['examples','runtime','failures']},indent=2))
if __name__=='__main__':main()
