"""Restore pinned MIT course source; download CC-BY data and open model files.
No external code execution and no hosted inference API are used.
"""
import argparse,hashlib,json,shutil,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def download(url,path,expected):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists() and sha(path)==expected:return
 temp=path.with_suffix(path.suffix+'.download')
 urllib.request.urlretrieve(url,temp)
 if sha(temp)!=expected:raise RuntimeError('Download checksum mismatch: '+str(path))
 temp.replace(path)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--download-model',action='store_true');args=parser.parse_args()
 provenance=json.loads((ROOT/'evidence/provenance.json').read_text())
 for folder in ['far-trans','far-trans-llm']:
  out=ROOT/'course/project'/folder;out.mkdir(parents=True,exist_ok=True)
  for path in (ROOT/'vendor'/folder).iterdir():
   if path.is_file():shutil.copyfile(path,out/path.name)
 for file,digest in provenance['source_files'].items():assert sha(ROOT/'course'/file)==digest
 archive=ROOT/'data/FAR-Trans.zip';download('https://researchdata.gla.ac.uk/1658/1/FAR-Trans.zip',archive,provenance['data_archive_sha256'])
 with zipfile.ZipFile(archive) as z:
  for name in ['asset_information.csv','close_prices.csv','customer_information.csv','transactions.csv']:
   target=ROOT/'data/FAR-Trans'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read('FAR-Trans/'+name))
 if args.download_model:
  files=json.loads((ROOT/'evidence/model_files.json').read_text());revision=provenance['model_revision']
  for name,info in files.items():download('https://huggingface.co/'+provenance['model_repository']+'/resolve/'+revision+'/'+name,ROOT/'models'/name,info['sha256'])
 print('Pinned sources and data restored. Model '+('downloaded/verified.' if args.download_model else 'not downloaded; use --download-model for inference.'))
if __name__=='__main__':main()
