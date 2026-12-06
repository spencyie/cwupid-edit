"""The compliance judge's input, built as the code that trained and qualified H1b built it.

Copied from training/fast/judge/data.py (git blob e007c351: the same file on claude/compliance-judge-20261111,
where H1b was trained, and on the top-up branches codex/topup-*-20261120, where it was qualified), reduced to the
one form H1b is scored in: the request shown bare, no clause list, nothing withheld, photos not mirrored
(predict.py --topup-score refuses any other form). test_judge.py compares this file with that one when the
branch is on the machine.

Order of the input (plan of record section 9; judge/data.py):

    a fixed system line
    "Original photo:"  + the untouched photo
    "Edited photo:"    + the result
    "Request: " + the request

Both photos go through the base model's own image processor at no more than 256 x 256 pixels in area (H1b was
trained and qualified at ``--image-edge 256``; register item judge.model: "reading 256-pixel photos"). The files
are read as they are, with no colour conversion, and a result of another size than the untouched photo is first
resized to it. Nothing else is shown to the judge: no comparison image, no measured value (plan section 1).
"""
from __future__ import annotations

from typing import Any, List, Sequence, Tuple

# judge/data.py lines 20 to 24.
SYSTEM = ('You judge photo edits. You are shown an original photo, an edited version of it, and a request. '
          'Decide how far the edit carries out the request.')
MIN_PIXELS = 64 * 64
# H1b's size: box_h1.sh EDGE=256 (training), predict.py --topup-score requires --image-edge 256 (qualification).
IMAGE_EDGE = 256
IMAGE_TOKEN = '<|image_pad|>'
VISION_END_TOKEN = '<|vision_end|>'


def tail_text(request: str) -> str:
    """The text after the two photos (judge/data.py tail_text, with no clause list and nothing withheld)."""
    return 'Request: ' + request


def messages(tail: str) -> list:
    """judge/data.py messages, unchanged."""
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'Original photo:'}, {'type': 'image'},
                                         {'type': 'text', 'text': 'Edited photo:'}, {'type': 'image'},
                                         {'type': 'text', 'text': tail}]}]


def splice(ids: Sequence[int], image_id: int, counts: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Expand each single image placeholder to its token count. Returns (ids, old index -> new index).
    judge/data.py splice, unchanged."""
    out, shift, where = [], [], 0
    for token in ids:
        shift.append(len(out))
        if token == image_id:
            out += [image_id] * counts[where]
            where += 1
        else:
            out.append(token)
    if where != len(counts):
        raise ValueError('expected %d image placeholders, found %d' % (len(counts), where))
    return out, shift


def image_inputs(image_processor, merge: int, max_pixels: int, untouched, result) -> tuple:
    """(pixel values, grid, image token counts) of the two photos, untouched first. PIL images.

    The body of judge/data.py's Prompt.images, as a function of the image processor alone, so a render
    worker (prepared.py) can run it without the tokenizer and Prompt.images runs the same lines."""
    from PIL import Image
    original, candidate = untouched.convert('RGB'), result.convert('RGB')
    if candidate.size != original.size:
        candidate = candidate.resize(original.size, Image.LANCZOS)
    out = image_processor(images=[original, candidate], min_pixels=MIN_PIXELS, max_pixels=max_pixels,
                          return_tensors='pt')
    grid = out['image_grid_thw'].long()
    counts = [int(t * hh * ww) // (merge ** 2) for t, hh, ww in grid.tolist()]
    return out['pixel_values'], grid, counts


def load_image_processor(pin_dir) -> tuple:
    """(the base model's image processor, its merge size) without the tokenizer, for a render worker.
    The same class and settings as ``Prompt.from_pin(pin_dir).processor.image_processor``: both read the
    pin's preprocessor_config.json (ModelScorers compares the two on a triple when it loads)."""
    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(pin_dir, local_files_only=True)
    return processor, processor.merge_size


def open_unmanaged(path):
    """A photo file as the judge's loader reads it: PIL, RGB, no colour management (judge/data.py line 92)."""
    from PIL import Image
    with Image.open(path) as image:
        return image.convert('RGB')


class Prompt:
    """Token ids and pixel tensors for one (untouched, result, request). judge/data.py Prompt.

    ``processor`` is the base model's processor (``Prompt.from_pin``), or a stand-in with the same four members
    in the CPU tests: ``tokenizer``, ``image_processor``, ``apply_chat_template``.
    """

    def __init__(self, processor: Any, max_pixels: int = IMAGE_EDGE ** 2):
        self.max_pixels = max_pixels
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.image_id = self.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        self.vision_end = self.tokenizer.convert_tokens_to_ids(VISION_END_TOKEN)
        self.merge = processor.image_processor.merge_size

    @classmethod
    def from_pin(cls, pin_dir, max_pixels: int = IMAGE_EDGE ** 2) -> 'Prompt':
        from transformers import AutoProcessor
        return cls(AutoProcessor.from_pretrained(pin_dir, local_files_only=True), max_pixels)

    def text(self, request: str) -> str:
        return self.processor.apply_chat_template(messages(tail_text(request)), tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    def build(self, request: str, counts: Sequence[int]) -> Tuple[List[int], int]:
        """(token ids, position of the second photo's end marker). The judge's score is read at the last token."""
        encoded = self.tokenizer(self.text(request), add_special_tokens=False, return_offsets_mapping=True)
        ids, shift = splice(encoded['input_ids'], self.image_id, counts)
        ends_of_images = [shift[i] for i, token in enumerate(encoded['input_ids']) if token == self.vision_end]
        if len(ends_of_images) != 2:
            raise ValueError('expected two image end markers')
        return ids, ends_of_images[1]

    def images(self, untouched, result) -> tuple:
        """(pixel values, grid, image token counts) of the two photos, untouched first. PIL images."""
        return image_inputs(self.processor.image_processor, self.merge, self.max_pixels, untouched, result)

    def item(self, untouched, result, request: str) -> dict:
        """One row for training.fast.backbone.pad_inputs, as judge/data.py Collate builds it."""
        pixels, grid, _ = self.images(untouched, result)
        return self.item_prepared(pixels, grid, request)

    def item_prepared(self, pixels, grid, request: str) -> dict:
        """As ``item``, from pixel values and a grid already made by ``image_inputs`` (in a render worker)."""
        import torch
        grid = torch.as_tensor(grid).long()
        counts = [int(t * hh * ww) // (self.merge ** 2) for t, hh, ww in grid.tolist()]
        ids, change_at = self.build(request, counts)
        return {'input_ids': torch.tensor(ids, dtype=torch.long), 'pixel_values': pixels, 'image_grid_thw': grid,
                'change_at': change_at}
