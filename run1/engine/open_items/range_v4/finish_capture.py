"""Finish this active capture: audit, release bridge, score, then build review panels.

No rendering, fitting, retries, or model changes occur here. Incomplete/error
batches stop; the original renderer alone owns native requests.
"""
from pathlib import Path
import sys,time,subprocess,datetime
HERE=Path(__file__).resolve().parent
LOG=Path('/path/to/cwupid_units_translation_20261016/out/XRF4_test_run.log')
while True:
    text=LOG.read_text() if LOG.exists() else ''
    if 'done 218' in text:break
    current=text.rsplit('RESUMING_FROM_RECEIPTS',1)[-1]
    if 'Traceback' in current or 'SKIPPED' in current or 'retry ' in current:
        raise RuntimeError('Capture log needs inspection; no scoring or bridge release performed')
    time.sleep(2)
subprocess.run([sys.executable,str(HERE/'verify_capture.py')],check=True)
lock=Path('/path/to/Library/Application Support/Claude/side-session-notes/local_9a7a0d00-e46d-4d81-9d1f-e5e848b6fb45/LIGHTROOM_BRIDGE_LOCK.md')
now=datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
with lock.open('a') as f:
    f.write(f'\n- {now}: Colour-range XRF4 DONE218/218; all source/output hashes and complete JPEG decodes verified, zero retries/skips, all68 freeze hashes match. Original run_jobs loop completed. Bridge RELEASED back to XM at1005. Frozen scoring and actual-image review continue independently; no further render request queued.\n')
print('CAPTURE VERIFIED; BRIDGE RELEASED',flush=True)
for args in [('evaluate.py','test'),('visualise.py','test'),('visualise_failures.py','test')]:
    subprocess.run([sys.executable,str(HERE/args[0]),*args[1:]],check=True)
print('SCORING AND PANELS COMPLETE; manual image review required',flush=True)
