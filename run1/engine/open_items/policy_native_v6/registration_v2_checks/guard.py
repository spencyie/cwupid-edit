from pathlib import Path
import json,os,subprocess,time,sys,hashlib
work=Path(__file__).parent;assert not (work/'native_v6_current_tests_1020').exists()
script=work/'run_native_v6_current_tests_1020.py';env=dict(os.environ)
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1'
env['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
start=time.monotonic();peak=0;stop=None
with (work/'native_v6_current_tests_1020.log').open('xb') as log:
 child=subprocess.Popen([sys.executable,str(script)],env=env,stdout=log,stderr=subprocess.STDOUT)
 receipt=work/'native_v6_current_tests_1020_guard.json';r={'pid':child.pid,'driver_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'hard_seconds':190,'rss_bytes':1600000000};receipt.write_text(json.dumps(r,indent=2)+'\n')
 while child.poll() is None:
  raw=subprocess.run(['ps','-p',str(child.pid),'-o','rss='],capture_output=True,text=True).stdout.strip()
  if raw:peak=max(peak,int(raw)*1024)
  if peak>1600000000:stop='RSS limit'
  if time.monotonic()-start>190:stop='hard wall'
  if stop:
   child.terminate()
   try:child.wait(timeout=3)
   except subprocess.TimeoutExpired:child.kill();child.wait()
   break
  time.sleep(.15)
 r.update(exit_code=child.wait(),peak_rss_bytes=peak,elapsed_seconds=time.monotonic()-start,stopped=stop);receipt.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n');print(json.dumps(r),flush=True)
sys.exit(r['exit_code'])
