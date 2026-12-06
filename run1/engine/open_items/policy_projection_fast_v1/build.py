"""Build the checked-in C source using the local system compiler, without download."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name('kernel.c')
    library = args.out/('projection.dylib' if platform.system() == 'Darwin' else 'projection.so')
    flags = ['-dynamiclib'] if platform.system() == 'Darwin' else ['-shared', '-fPIC']
    command = ['cc', '-O3', '-std=c99', '-ffp-contract=off', *flags, str(source), '-o', str(library)]
    subprocess.run(command, check=True)
    compiler = subprocess.check_output(['cc', '--version'], text=True).splitlines()[0]
    record = {'schema': 'precise-float32-projection-build/1', 'command': command,
        'compiler': compiler, 'platform': platform.platform(), 'abi_version': 1,
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'library': str(library.resolve()), 'library_sha256': hashlib.sha256(library.read_bytes()).hexdigest()}
    (args.out/'build_receipt.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record))


if __name__ == '__main__': main()
