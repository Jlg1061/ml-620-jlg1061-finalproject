"""Download missing reproducibility inputs and verify all pinned SHA-256 hashes."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.author_ssf import AUTHOR_HASHES, AUTHOR_REVISION


DATA_URL = 'https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip'
ARCHIVE_SHA256 = '97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883'
CSV_HASHES = {
    'monday.csv': '51fe5dc962626efb4ae70dce0303072fb780da0932822b651202ee9c2fbc1aff',
    'tuesday.csv': 'e2a0a5b631dfc6b455cc9f9a88b944110637d70a7f74171473925f76f38b6b0c',
    'wednesday.csv': 'bf46c5f3c792e8817381f724511229569606918eaf07ac986d7a2592b6341bc2',
    'thursday.csv': '78a4d11eaf473d099e30e71ddb01e0f38218e844c0a9cdd36602145d674af482',
    'friday.csv': 'ebd499e6f23bd59f9cb81bec28178491b02b925fa5640a24215c9437d79482d0',
}
AUTHOR_BASE = f'https://raw.githubusercontent.com/xinchen930/SSF-Strategic-Selection-and-Forgetting/{AUTHOR_REVISION}'


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise ValueError(f'checksum mismatch: {path}; preserve and inspect the existing file')


def download(url: str, target: Path, expected: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.download-part')
    if partial.exists():
        raise FileExistsError(f'incomplete download exists: {partial}; inspect it before retrying')
    print(f'Downloading {url} to {target}', flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, partial.open('xb') as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        check(partial, expected)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def prepare_author_sources(*, author_dir: Path, allow_download: bool) -> None:
    for name, digest in AUTHOR_HASHES.items():
        path = author_dir / name
        if not path.is_file():
            if not allow_download:
                raise FileNotFoundError(f'missing {path}; run without --offline to download it')
            download(f'{AUTHOR_BASE}/{name}', path, digest)
        check(path, digest)


def prepare_inputs(*, data_dir: Path, author_dir: Path, allow_download: bool) -> None:
    extracted = data_dir / 'extracted'
    missing_csv = [name for name in CSV_HASHES if not (extracted / name).is_file()]
    archive = data_dir / 'CICIDS2017_improved.zip'
    if archive.exists():
        check(archive, ARCHIVE_SHA256)
    elif missing_csv:
        if not allow_download:
            raise FileNotFoundError(f'missing {archive}; run without --offline to download it')
        download(DATA_URL, archive, ARCHIVE_SHA256)
    if missing_csv:
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            if len(names) != len(CSV_HASHES) or set(names) != set(CSV_HASHES):
                raise ValueError('archive does not contain exactly the expected five CSV files')
            for name in missing_csv:
                target = extracted / name
                partial = target.with_name(target.name + '.extract-part')
                if partial.exists():
                    raise FileExistsError(f'incomplete extraction exists: {partial}; inspect it before retrying')
                try:
                    with zf.open(name) as source, partial.open('xb') as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                    check(partial, CSV_HASHES[name])
                    partial.replace(target)
                except BaseException:
                    partial.unlink(missing_ok=True)
                    raise
    for name, digest in CSV_HASHES.items():
        check(extracted / name, digest)
    prepare_author_sources(author_dir=author_dir, allow_download=allow_download)
    print('Verified five CICIDS2017 CSVs and both pinned author files.', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='verify existing inputs without downloading')
    parser.add_argument('--authors-only', action='store_true', help='prepare only the pinned author source files')
    args = parser.parse_args()
    if args.authors_only:
        prepare_author_sources(author_dir=Path('third_party/ssf-audit'), allow_download=not args.offline)
        print('Verified pinned author files.', flush=True)
    else:
        prepare_inputs(data_dir=Path('data/cicids2017/engelen2022'),
                       author_dir=Path('third_party/ssf-audit'), allow_download=not args.offline)


if __name__ == '__main__':
    main()
