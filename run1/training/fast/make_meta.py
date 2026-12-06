"""Write META.pkl (decoder configuration, taps, processor bounds) for a records
directory, from the profile and the frame's MODEL_CONFIG.json, without the
original runtime (gpu_parity.py writes the same file from the live runtime).

  python -m training.fast.make_meta --config prepared/SFT.json --model-config driver/CONFIG.json \
      --model-dir model --open-items OPEN_ITEMS --out records/META.pkl
"""
import argparse
import json
import pickle
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--model-config', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--open-items', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    from . import cpu_capture
    cpu_capture._init_worker(str(args.config), 1, str(args.open_items))
    s = cpu_capture._STATE
    model = json.loads(args.model_config.read_text())
    qwen = json.loads((args.model_dir / 'config.json').read_text())
    hidden = qwen.get('text_config', qwen)['hidden_size']
    taps = tuple(model['memory_layers'])
    decoder = s['profile'].config(s['schema'], memory_width=hidden, memory_layers=taps, width=model['decoder_width'],
                                  layers=model['decoder_layers'], attention_heads=model['decoder_attention_heads'],
                                  feedforward_width=model['decoder_feedforward_width'])
    config = s['config']
    meta = {'decoder_config': decoder.to_dict(), 'request': dict(config['request']), 'taps': taps,
            'min_pixels': config['min_pixels'], 'max_pixels': config['max_pixels'],
            'role_prompt': config['role_prompts']['editor']}
    args.out.write_bytes(pickle.dumps(meta))
    print('META', hidden, taps, len(decoder.heads), 'heads')


if __name__ == '__main__':
    main()
