"""Metadata-only MDEV1 migration audit; never decodes any source image.

Supersedes an unexecuted pixel-demo sketch. Complete retained-family native
scope must be freshly staged by the source agent before new pixel work.
"""
import copy,hashlib,json,sys
from pathlib import Path

ROOT=Path('/path/to/lrxm/jpath/masked_export_v3_20261023')
sys.path.insert(0,str(ROOT))
from algorithmic_tools_20261022.masked_export_v3.native_local import split_native_local
from algorithmic_tools_20261022.masked_export_v3.layers import digest
sys.path[:0]=[str(ROOT/'legacy'),'/path/to/lrxm/sft_audit_code_20261022/research/jarvisevo_successor/units_translation_20261016']
import recipe_renderer,jpath_masks
from training_scope import native_has_heal_remove

SET=Path('/path/to/lrxm/jpath/masks/sets/MDEV1')
FAMILIES=['224746e0-2e95-4439-8b10-c84b227ec9c4','03e119db-9cb9-4d5d-b203-a7dd5677ff54','0c913ae9-6d0a-439a-93e0-9778d8575fb2','22cc5ad9-b143-491e-a533-3295415ff98e']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def main():
    out=ROOT/'native_local_metadata_v3';out.mkdir(exist_ok=False)
    selection=json.loads((SET/'selection.json').read_text());selected=[r for r in selection['pairs'] if r['family'] in FAMILIES];assert len(selected)==len(FAMILIES)
    results=[]
    for row in selected:
        folder=SET/'cases'/row['variant'];native={role:(folder/f'preview_{role}_settings.xmp').read_bytes() for role in ['before','after']}
        for role,raw in native.items():
            if native_has_heal_remove(raw):raise ValueError('excluded supplied native role '+row['family']+'/'+role)
        recipe=jpath_masks.attach(recipe_renderer.recipe_from_xmp_text(native['after']),native['after']);original=copy.deepcopy(recipe)
        migration=split_native_local(recipe,native_xmps=native);assert recipe==original
        expected=[]
        for correction in original['local']['corrections']:
            correction=copy.deepcopy(correction)
            for name in ['LocalDehaze','LocalClarity2012']:
                correction['sliders'].pop(name,None);correction['all'].pop(name,None)
            if correction['sliders'] or correction.get('curves'):expected.append(correction)
        assert migration['legacy_recipe']['local']['corrections']==expected
        assert migration['legacy_recipe']['local']['tables']==original['local']['tables']
        assert all(tool['normalized_action'] is None for target in migration['targets'] for tool in target['tools'])
        result={'family':row['family'],'pending_targets':len(migration['targets']),'pending_tools':sum(len(t['tools']) for t in migration['targets']),'other_corrections_exactly_preserved':True,'mask_definition_sha256':digest([c['masks'] for c in original['local']['corrections']]),'metadata_rasterizer_refusals':jpath_masks.check(original['local']['corrections']),'supplied_native_sha256':{k:hashlib.sha256(v).hexdigest() for k,v in native.items()},'image_decode_performed':False,'complete_retained_native_scope_qualified':False,'status':'metadata/parser audit only; no pixel evidence, normalized labels or admission'}
        results.append(result);write(out/(row['family'][:8]+'_pending_migration.json'),migration);print(json.dumps(result),flush=True)
    write(out/'summary.json',{'families':len(results),'pending_targets':sum(r['pending_targets'] for r in results),'pending_tools':sum(r['pending_tools'] for r in results),'results':results,'image_decode_performed':False,'normalized_actions_emitted':0,'runner_sha256':sha(__file__),'status':'pixel demonstration intentionally deferred until complete all-retained scope is freshly staged'})


if __name__=='__main__':main()
