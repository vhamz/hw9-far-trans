"""One separately timed, from-scratch classical run; retain exact protocol match."""
import sys,subprocess,time,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
env=dict(os.environ,PYTHONHASHSEED='0');start=time.perf_counter()
r=subprocess.run([sys.executable,str(ROOT/'course/project/far-trans/starter.py'),'run','--data-dir',str(ROOT/'data/FAR-Trans'),'--output-dir',str(ROOT/'outputs/baseline_timed')],env=env,capture_output=True,text=True,check=True)
seconds=time.perf_counter()-start
(ROOT/'outputs/baseline_timed/console.txt').write_text(r.stdout)
a=json.loads((ROOT/'outputs/baseline/metrics.json').read_text());b=json.loads((ROOT/'outputs/baseline_timed/metrics.json').read_text());assert a==b
result={'seconds':seconds,'scope':'complete four-classical-baseline CLI subprocess including imports, data loading, scoring, evaluation and file writes','per_method_seconds':'not separately measured','identical_original_metrics':True,'protocol_hash':a['protocol_hash']};(ROOT/'evidence/baseline_timing.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
