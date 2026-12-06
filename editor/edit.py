"""Edit one photo from a request: ``uv run editor edit photo.jpg "make it warmer"``.

Every model step calls run 1's own code, in the order its RL trainer (run1/training/fast/rl_train.py) uses it:

  input    rl_capture.programless_record + rl_train.Photos: the photo and the request text only
  edit     the sampler at noise 1e-6, which gives the most likely edit; local brush masks switched off, as in run 1
  render   the renderer at a 512-pixel long edge (what the reward scored), then the full-size export

The output is the edited JPEG and the edit itself (the slider values, as a JSON program). Photos are first made like
run 1's photos: upright, Display P3, at most 2,560 pixels on the long edge.

This needs the editor's weights and the renderer's tables, which are not released yet (docs/weights.md).
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import pickle
import time
from pathlib import Path

from . import paths, weights

MAX_EDGE, MIN_EDGE, SEED = 2560, 256, 20261125
P3_PROFILE_CANDIDATES = ('/System/Library/ColorSync/Profiles/Display P3.icc',)


def p3_profile(explicit: Path | None):
    """A Display P3 ICC profile. Run 1's photos are Display P3 JPEGs; other photos are converted to it."""
    for candidate in ([explicit] if explicit else []) + [Path(p) for p in P3_PROFILE_CANDIDATES]:
        if candidate and Path(candidate).is_file():
            return Path(candidate).read_bytes()
    return None


def prepare_photo(raw: bytes, out_dir: Path, icc: bytes | None) -> tuple[Path, str, list[str]]:
    """Photo bytes -> (prepared JPEG, its SHA-256, what was changed). A run-1-like photo is kept byte for byte."""
    from PIL import Image, ImageCms, ImageOps
    Image.MAX_IMAGE_PIXELS = 200_000_000
    im = Image.open(io.BytesIO(raw))
    im.load()
    fmt, changed = im.format, []
    profile = im.info.get('icc_profile')
    if max(im.size) < MIN_EDGE:
        raise SystemExit('That photo is too small (under %d pixels).' % MIN_EDGE)
    description = ''
    if profile:
        try:
            description = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile))).strip()
        except Exception:
            description = 'unreadable'
    is_p3 = description == 'Display P3'
    turn = (im.getexif().get(274) or 1) != 1
    if fmt == 'JPEG' and im.mode == 'RGB' and is_p3 and not turn and max(im.size) <= MAX_EDGE:
        data = raw
    else:
        if icc is None:
            raise SystemExit('This photo is not a Display P3 JPEG, and no Display P3 ICC profile was found to convert '
                             'it. Pass one with --p3-profile.')
        if turn:
            im = ImageOps.exif_transpose(im)
            changed.append('turned upright')
        if im.mode in ('RGBA', 'LA', 'PA') or (im.mode == 'P' and 'transparency' in im.info):
            rgba = im.convert('RGBA')
            flat = Image.new('RGB', rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.getchannel('A'))
            im = flat
            changed.append('transparent areas made white')
        target = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        if not is_p3:
            if profile and description != 'unreadable':
                source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
                if im.mode not in ('RGB', 'CMYK', 'L'):
                    im = im.convert('RGB')
                im = ImageCms.profileToProfile(im, source, target, outputMode='RGB',
                                               renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
                changed.append('colours converted from %s to Display P3' % (description or 'its profile'))
            else:
                im = ImageCms.profileToProfile(im.convert('RGB'), ImageCms.createProfile('sRGB'), target,
                                               outputMode='RGB', renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
                changed.append('no readable colour profile, so treated as sRGB and converted to Display P3')
        elif im.mode != 'RGB':
            im = im.convert('RGB')
        if max(im.size) > MAX_EDGE:
            scale = MAX_EDGE / max(im.size)
            old = im.size
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
            changed.append('shrunk from %d x %d to %d x %d' % (*old, *im.size))
        out = io.BytesIO()
        im.save(out, 'JPEG', quality=95, subsampling=0, icc_profile=icc)       # no EXIF is written
        data = out.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    path = out_dir / ('%s_input.jpg' % sha[:16])
    path.write_bytes(data)
    return path, sha, changed


class Editor:
    """Run 1's editor, loaded once: Qwen3.5-4B with the trained language layers, the decoder and the renderer."""

    def __init__(self, weights_dir: Path = paths.WEIGHTS, device: str = 'cuda:0'):
        weights.require_all()
        paths.setup()
        config = paths.write_renderer_config()       # assets/renderer/run1_SFT.json, every path absolute
        import torch
        torch.backends.mha.set_fastpath_enabled(False)
        from training.fast import backbone as backbone_module, batch as batch_module, decoder as decoder_module
        from training.fast import engine, laws as laws_module, pool as pool_module, rl_train, sampler as sampler_module
        from training.fast.backbone import bind_fla
        from training.fast.batch import DecoderSchema
        from training.fast.cpu_capture import _STATE, _init_worker
        from training.fast.retokenize import Prompt
        from training.fast.sampler import Sampler
        from training.fast.train import build_model, full_trainable
        # rl_train.run's defaults, which run 1 did not change
        backbone_module.SYNC_FREE = decoder_module.SYNC_FREE = True
        batch_module.SHARED_KV = batch_module.CARD_CHUNKED = True
        decoder_module.CHECKPOINT_BLOCKS = decoder_module.PACKED_UPLOAD = True
        laws_module.CENTRE_BOUND = None
        sampler_module.WAIT_ANY, sampler_module.WAIT_MIN, sampler_module.BANKED_SAMPLING = True, 1, True
        self.torch, self.engine, self.rl_train, self.sm, self.pm = torch, engine, rl_train, sampler_module, pool_module
        self.config, self.device = Path(config), device
        self.meta = pickle.loads((weights_dir / 'META.pkl').read_bytes())
        _init_worker(str(self.config), 100000, str(paths.OPEN_ITEMS))
        self.frame = dict(_STATE)
        spec = rl_train.pool_spec(self.config, paths.OPEN_ITEMS, paths.RUN1)
        spec['cache_sources'] = 2
        self.pool = pool_module.InlinePool(spec, renderer=self.frame['renderer'], schema=self.frame['schema'])
        actor, decoder = build_model(paths.BASE_MODEL, paths.OPEN_ITEMS, self.meta, device=device, rank=128,
                                     adapter=False)
        self.qwen = actor.model
        bind_fla(self.qwen)
        full_trainable(actor)
        named = {n: p for n, p in actor.named_parameters() if p.requires_grad}
        saved = torch.load(weights_dir / 'backbone.pt', map_location=device, mmap=True)
        if sorted(saved) != sorted(named):
            raise ValueError('backbone tensors differ from the trainable set')
        with torch.no_grad():
            for k, v in saved.items():
                named[k].copy_(v)
        del saved
        decoder.load_state_dict(torch.load(weights_dir / 'decoder.pt', map_location=device, mmap=True))
        actor.eval().requires_grad_(False)
        decoder.eval().requires_grad_(False)
        self.tables = engine.Tables(self.frame['profile'], self.frame['schema'], decoder.config)
        schema = DecoderSchema.from_decoder(decoder)
        masked = {h.name: (list(h.values).index('brush'),) for h in self.tables.heads
                  if h.name in ('node_kind', 'leaf_kind') and 'brush' in list(h.values)}
        names = [h.name for h in schema.heads]
        batch_module.MASKED_CHOICES = {names.index(n): c for n, c in masked.items()}
        self.sampler = Sampler(self.tables, decoder, seed=SEED, max_rows=128)
        self.sampler.masked = {self.tables.head_index[n]: c for n, c in masked.items()}
        self.prompt = Prompt(paths.PIN)
        if self.prompt.image_id != actor.config.image_token_id:
            raise ValueError('image token differs')
        self.image_token = actor.config.image_token_id

    def edit(self, photo: Path, sha: str, request: str) -> list:
        """The most likely edit (a program of tool settings) for one photo and one request."""
        from training.fast.rl_capture import programless_record
        key = 'photo:' + sha
        self.pool.register(key, photo, sha)
        record = programless_record({'pair_id': key, 'before_sha256': sha}, photo, self.prompt, self.meta)
        photos = self.rl_train.Photos([record], self.meta, paths.PIN, self.image_token,
                                      config_path=self.config, request_map={key: request})
        photos.prompt, photos.processor = self.prompt, self.prompt.processor
        item = photos.item(0)
        self.sampler.seed = SEED
        self.sampler.reseed(0)
        old = self.sm.NOISE
        self.sm.NOISE = 1e-6
        try:
            with self.torch.no_grad():
                taps = self.rl_train.taps_for(self.qwen, [item], tuple(self.meta['taps']), device=self.device, chunk=8,
                                              image_token_id=self.image_token)
                logs = [self.engine.Log('edit_0')]
                runner = self.sm.RolloutRunner(self.sampler, taps, [int(item['input_ids'].shape[0])],
                                               rasterize=lambda block, structural: self.pool.submit('raster', key,
                                                                                                    structural))
                runner.add([{'gen': self.engine.rollout(self.tables, lg), 'log': lg, 'block': 0, 'wave': 0}
                            for lg in logs])
                while runner.pending():
                    runner.step(block=True)
        finally:
            self.sm.NOISE = old
        lg = logs[0]
        if lg.terminal != 'pending_validation':
            raise SystemExit('No usable edit was made (%s). Try another request.' % lg.terminal)
        bad = self.pm._validate(lg.program)
        if bad['reason']:
            raise SystemExit('No usable edit was made: %s' % bad['reason'][-300:])
        return lg.program

    def render(self, photo: Path, sha: str, program: list, full_size: bool = True):
        """Draw a program on the photo: the full-size export, or the 512-pixel version the reward scored."""
        import numpy as np
        from training.fast.reward import pool_reward as pr
        key = 'photo:' + sha
        source = self.pm._source(key, str(photo), sha)
        ctx = self.pm._context(key, str(photo), sha)
        if full_size:
            image, _ = ctx.render(copy.deepcopy(program), export=True, output_shape=tuple(source.shape[:2]))
        else:
            image, _ = ctx.render(copy.deepcopy(program))
        return pr.to_srgb(np.asarray(image, np.float32), pr.file_profile(str(photo)))


def run(photo: Path, request: str, out: Path | None, *, device: str, p3: Path | None, small: bool) -> None:
    from PIL import Image
    import numpy as np
    weights.require_all()
    out = out or photo.with_name(photo.stem + '_edited.jpg')
    work = out.parent
    work.mkdir(parents=True, exist_ok=True)
    prepared, sha, changed = prepare_photo(photo.read_bytes(), work, p3_profile(p3))
    for line in changed:
        print('photo:', line)
    t0 = time.time()
    editor = Editor(device=device)
    print('loaded in %.0f s' % (time.time() - t0))
    t0 = time.time()
    program = editor.edit(prepared, sha, request)
    print('edit in %.2f s' % (time.time() - t0))
    pixels = editor.render(prepared, sha, program, full_size=not small)
    Image.fromarray(np.clip(np.round(pixels * 255), 0, 255).astype(np.uint8)).save(out, 'JPEG', quality=94,
                                                                                   subsampling=0)
    out.with_suffix('.json').write_text(json.dumps({'request': request, 'photo_sha256': sha, 'program': program},
                                                   indent=1, default=str))
    print('wrote', out, 'and', out.with_suffix('.json'))
