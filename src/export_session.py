"""Documented HW9 JSON derivative allowed by homework3.md.
Preserve source response items unchanged and embed generated code/results.
No claim that this scoped JSON wrapper is a byte-identical native export.
"""
from pathlib import Path
import json,hashlib,datetime
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/Users/kmyusupov/.codex/sessions/2026/10/14/rollout-2026-10-14T17-00-02-01a13ab6-855f-7973-9dc1-c82bd7cde4fd.jsonl')
START='2026-12-02T14:01:55'

def sha(data):return hashlib.sha256(data).hexdigest()
def main():
 target=Path('/Users/kmyusupov/Downloads/HW9_submission');target.mkdir(exist_ok=True)
 native=SOURCE.read_bytes();records=[];models=set()
 for line in native.splitlines():
  row=json.loads(line);payload=row.get('payload',{})
  if row.get('timestamp','')<START:continue
  if row['type']=='turn_context' and payload.get('model'):models.add(payload['model'])
  if row['type']!='response_item' or payload.get('type')=='reasoning' or payload.get('role') in ['developer','system']:continue
  records.append(row)
 generated={}
 for folder in ['src','vendor']:
  for path in sorted((ROOT/folder).rglob('*.py')):generated[str(path.relative_to(ROOT))]=dict(sha256=sha(path.read_bytes()),text=path.read_text())
 artifacts={}
 for folder in ['outputs/baseline','outputs/baseline_timed','outputs/experiment','outputs/main_official','outputs/ablation_official','outputs/provided_ranker','evidence']:
  for path in sorted((ROOT/folder).rglob('*')):
   if not path.is_file() or 'generation_cache' in path.parts or path.suffix not in ['.json','.jsonl','.csv','.txt']:continue
   artifacts[str(path.relative_to(ROOT))]=dict(sha256=sha(path.read_bytes()),text=path.read_text())
 inputs={}
 for name in ['homework2.md','homework3.md','Khamzat_Yusupov_session1_session.json']:
  path=Path('/Users/kmyusupov/Downloads')/name;inputs[name]=dict(sha256=sha(path.read_bytes()),text=path.read_text())
 report=ROOT/'outputs/report/Khamzat_Yusupov_HW9_report.pdf'
 export=dict(format='Documented HW9 coursework JSON derivative',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),student='Khamzat Yusupov',scope='This native thread from the first HW9 instruction on 2026-12-02 onwards; shared prior Session 1 supplied as an input artifact.',derivation='Source user/assistant messages and complete tool-call/tool-result response items are included unchanged. Internal reasoning, system/developer instructions, usage telemetry and unrelated earlier coursework are omitted. Generated Python source and full textual experimental outputs are embedded verbatim. Duplicate generation-cache blobs and large downloaded public weights/data are not re-embedded: their outputs are already present in generation logs and their immutable versions/checksums are supplied. This is a valid single JSON document, not a JSONL file renamed to .json and not an unmodified native export.',source_native_file=str(SOURCE),source_snapshot_sha256=sha(native),ai_tools=sorted(models),experiment_commit=(ROOT/'evidence/experiment_commit.txt').read_text().strip(),report_sha256=sha(report.read_bytes()),inputs=inputs,records=records,generated_code=generated,artifacts=artifacts)
 path=target/'Khamzat_Yusupov_HW9_session.json';path.write_text(json.dumps(export,ensure_ascii=False,indent=2));check=json.loads(path.read_text());assert check['records']==records and check['generated_code']==generated and check['artifacts']==artifacts
 print(json.dumps(dict(path=str(path),bytes=path.stat().st_size,source_response_items=len(records),code_files=len(generated),artifact_files=len(artifacts),valid_json=True,source_items_unchanged=True)))
if __name__=='__main__':main()
