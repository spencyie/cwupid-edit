"""Confirm final receipt-ownership hardening preserved photo replay pixels."""
import json,sys
from pathlib import Path
import cv2
ROOT=Path('/path/to/lrxm/jpath/masked_export_v3_20261023')
sys.path.insert(0,str(ROOT))
import run_photo_trials as trial
from algorithmic_tools_20261022.masked_export_v3.layers import LayeredExport
from algorithmic_tools_20261022.resolution_v2.context import CanonicalWorkframe,pixel_sha256
from algorithmic_tools_20261022.colored_v2 import dehaze_v2
from algorithmic_tools_20261022.resolution_v2 import clarity_v2


def main():
    cv2.setNumThreads(1);row=trial.sources()[0]
    source=trial.decode_srgb(Path(row['before_path']));frame=CanonicalWorkframe.from_source(source,source_id=row['pid'])
    F=trial.jpath_fast.Fast(ROOT/'legacy_cfg.json','/path/to/jpath_20261019/fast/models_s3g')
    settings={'IncrementalTemperature':3,'IncrementalTint':-2,'Exposure2012':.2,'Contrast2012':8}
    base,receipt=trial.jpath_fast.render(frame.canonical_rgb,trial.jpath_fast.rr.recipe_from_settings(settings),F)
    state=LayeredExport(frame,base.clip(0,1),base_receipt=receipt);masks=trial.bindings(frame)
    for layer_id,tool,strength,name in trial.LAYERS:
        before=state.canonical;full=dehaze_v2.process(before,strength,color=1) if tool=='dehaze' else clarity_v2.process(before,strength)
        state.apply_layer(full,layer_id=layer_id,before_sha256=pixel_sha256(before),mask_binding=None if name is None else masks[name])
    rows=json.loads((ROOT/'photo_trial_v3/metrics.json').read_text())
    expected=next(r for r in rows if r['pid']==row['pid'] and r['size']=='native' and r['mode']=='projected_headroom_aligned')
    assert pixel_sha256(state.native)==expected['native_sha256'] and pixel_sha256(state.canonical)==expected['canonical_sha256']
    report={'pid':row['pid'],'final_native_sha256':pixel_sha256(state.native),'final_canonical_sha256':pixel_sha256(state.canonical),'original_photo_trial_hashes_match':True,'scope_checked_again_before_decode':True,'frozen_code':{p.name:trial.sha(p) for p in (ROOT/'algorithmic_tools_20261022/masked_export_v3').glob('*.py')}}
    trial.write(ROOT/'frozen_photo_replay.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
