"""Adopted design§Specificity/remix: exact first-pass coverage with family packing.

This metadata planner never admits a source, builds labels, loads pixels or
starts a training worker. Native action and prompt admission remain independent.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import collections,gzip,hashlib,heapq,json
from action_units_v2 import digest

VERSION='original-action-first-pass-batch-plan/1'


class BatchPlanHeld(ValueError):pass


def _sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
 return h.hexdigest()


def _hash(value):return type(value)is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _positive(*values):
 if any(type(v)is not int or v<=0 for v in values):raise BatchPlanHeld('explicit positive literal resource bounds required')


def _code():
 return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')}


@dataclass(frozen=True)
class Record:
 line:int
 pair_id:str
 family_id:str
 row_sha256:str
 source_record_sha256:str
 program_sha256:str
 training_admitted:bool


@dataclass(frozen=True)
class ManifestIndex:
 path:str
 manifest_sha256:str
 compressed_bytes:int
 expanded_bytes:int
 records:tuple
 source_code:tuple
 index_sha256:str

 def verify(self):
  if dict(self.source_code)!=_code() or _sha(Path(self.path))!=self.manifest_sha256:
   raise BatchPlanHeld('manifest or planner source changed')
  body={k:v for k,v in asdict(self).items() if k!='index_sha256'}
  if digest(body)!=self.index_sha256:raise BatchPlanHeld('original index changed')


def index_manifest(path,expected_sha256,*,max_compressed_bytes,max_expanded_bytes,max_row_bytes,max_records):
 """Bind every original in one bounded stream; any bad row holds the whole index."""
 _positive(max_compressed_bytes,max_expanded_bytes,max_row_bytes,max_records)
 path=Path(path).resolve()
 if not _hash(expected_sha256) or not path.is_file() or path.stat().st_size>max_compressed_bytes:
  raise BatchPlanHeld('bounded existing manifest and exact expected SHA required')
 if _sha(path)!=expected_sha256:raise BatchPlanHeld('manifest hash differs before indexing')
 code=_code();records=[];seen=set();expanded=0
 opener=gzip.open if path.suffix=='.gz' else open
 try:
  with opener(path,'rb') as stream:
   while True:
    raw=stream.readline(max_row_bytes+1)
    if not raw:break
    expanded+=len(raw)
    if len(raw)>max_row_bytes or expanded>max_expanded_bytes or len(records)>=max_records:
     raise BatchPlanHeld('complete manifest exceeds declared byte/record bound; no partial plan')
    row=json.loads(raw)
    if type(row)is not dict or row.get('split')!='train':raise BatchPlanHeld('first-pass index requires complete train-only records')
    pid,fid=row.get('pair_id'),row.get('family_id');program=row.get('original_program')
    if (type(pid)is not str or not pid or type(fid)is not str or not fid or pid in seen
        or type(row.get('training_admitted'))is not bool or not _hash(row.get('source_record_sha256'))
        or type(program)is not dict or type(program.get('calls'))is not list
        or program.get('pair_id')!=pid or program.get('family_id')!=fid or program.get('split')!='train'
        or program.get('program_sha256')!=digest(program['calls'])):
     raise BatchPlanHeld('complete unique source/program identity, hash and literal admission flag required')
    proof=program.get('original_provenance',{})
    if (type(proof)is not dict or proof.get('label_semantics')!='original_human_edits'
        or proof.get('conversion_status')!='complete' or proof.get('optimization_performed')is not False
        or proof.get('target_pixels_used_for_action_selection')is not False):
     raise BatchPlanHeld('original human actions required; fitted or incomplete targets cannot be planned')
    records.append(Record(len(records)+1,pid,fid,digest(row),row['source_record_sha256'],program['program_sha256'],row['training_admitted']));seen.add(pid)
 except (OSError,ValueError,TypeError) as error:
  if isinstance(error,BatchPlanHeld):raise
  raise BatchPlanHeld('complete manifest could not be indexed') from error
 if not records:raise BatchPlanHeld('nonempty complete original population required')
 if _code()!=code or _sha(path)!=expected_sha256:raise BatchPlanHeld('manifest/planner changed during indexing')
 body={'path':str(path),'manifest_sha256':expected_sha256,'compressed_bytes':path.stat().st_size,
       'expanded_bytes':expanded,'records':tuple(records),'source_code':tuple(sorted(code.items()))}
 # dataclasses are serialized identically to their public immutable fields.
 normalized={**body,'records':tuple(asdict(r) for r in records)}
 return ManifestIndex(**body,index_sha256=digest(normalized))


@dataclass(frozen=True)
class BatchPlan:
 index:ManifestIndex
 seed:str
 physical_batch:int
 accumulated_batch:int
 order:tuple
 plan_sha256:str

 def _body(self):
  return {'version':VERSION,'index_sha256':self.index.index_sha256,'seed':self.seed,
          'physical_batch':self.physical_batch,'accumulated_batch':self.accumulated_batch,'order':self.order}

 def verify(self):
  self.index.verify()
  if digest(self._body())!=self.plan_sha256 or sorted(self.order)!=list(range(len(self.index.records))):
   raise BatchPlanHeld('complete first pass changed; no repeated/dropped/padded originals')

 def batches(self):
  """Return immutable physical batches, keeping the actual partial final batch."""
  self.verify()
  return tuple(tuple(self.index.records[i] for i in self.order[start:start+self.physical_batch])
               for start in range(0,len(self.order),self.physical_batch))

 def receipt(self):
  self.verify();r=self.index.records;collisions={}
  for width in (self.physical_batch,self.accumulated_batch):
   counts=[];pairs=[];diversity=[]
   for start in range(0,len(self.order),width):
    batch=self.order[start:start+width];families=collections.Counter(r[i].family_id for i in batch)
    counts.append(len(batch)-len(families));pairs.append(sum(n*(n-1)//2 for n in families.values()));diversity.append(len(families))
   collisions[str(width)]={'batches':len(counts),'duplicate_family_presentations':sum(counts),
                         'batches_with_collision':sum(n>0 for n in counts),'same_family_pairs':sum(pairs),
                         'min_family_diversity':min(diversity),'max_family_diversity':max(diversity)}
  return {**{k:v for k,v in self._body().items() if k!='order'},'plan_sha256':self.plan_sha256,
          'manifest_sha256':self.index.manifest_sha256,'records':len(r),'unique_records':len(self.order),
          'families':len({v.family_id for v in r}),'complete_first_pass':True,'repeat_presentations':0,
          'omitted_records':0,'padding_records':0,'final_physical_batch_records':len(self.order)%self.physical_batch or self.physical_batch,
          'batch_collisions':collisions,'source_flags_admitted':sum(v.training_admitted for v in r),
          'execution_ready':False,'training_started':False,'labels_created':0,
          'scope':'source-bound metadata plan; no proof of native/prompt/field/repair/training admission',
          'method':'largest remaining family first within accumulated batches; stable seeded ties; no claim of global optimality',
          'held':['independent source/native/action/prompt/field admission','complete learning/exposure/resource schedule','explicit training release']}


def plan_first_pass(index,*,seed,physical_batch,accumulated_batch):
 """One record-balanced pass; pack families without target averaging or weighting."""
 if type(index)is not ManifestIndex or type(seed)is not str or not seed:raise BatchPlanHeld('exact source index and nonempty deterministic seed required')
 _positive(physical_batch,accumulated_batch)
 if accumulated_batch%physical_batch:raise BatchPlanHeld('physical batches must exactly partition full accumulated batches')
 index.verify();groups=collections.defaultdict(list)
 def stable(value):return hashlib.sha256((seed+'|'+value).encode()).digest()
 for i,r in enumerate(index.records):groups[r.family_id].append(i)
 for family in groups:groups[family].sort(key=lambda i:stable(index.records[i].pair_id))
 heap=[(-len(v),stable(f),f) for f,v in groups.items()];heapq.heapify(heap);order=[]
 while heap:
  deferred=[]
  for _ in range(accumulated_batch):
   if not heap:heap=deferred;heapq.heapify(heap);deferred=[]
   if not heap:break
   _,tie,family=heapq.heappop(heap);order.append(groups[family].pop())
   if groups[family]:deferred.append((-len(groups[family]),tie,family))
  for entry in deferred:heapq.heappush(heap,entry)
 body={'version':VERSION,'index_sha256':index.index_sha256,'seed':seed,'physical_batch':physical_batch,
       'accumulated_batch':accumulated_batch,'order':tuple(order)}
 result=BatchPlan(index,seed,physical_batch,accumulated_batch,tuple(order),digest(body));result.verify();return result
