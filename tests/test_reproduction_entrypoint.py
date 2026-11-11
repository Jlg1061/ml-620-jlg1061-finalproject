import hashlib
import io
import json
import sys
import zipfile

import pytest

from scripts import prepare_inputs, reproduce


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_prepare_extracts_only_verified_expected_files(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    author_dir = tmp_path / 'author'
    data_dir.mkdir()
    author_dir.mkdir()
    contents = {'monday.csv': b'one\n', 'tuesday.csv': b'two\n'}
    archive = data_dir / 'CICIDS2017_improved.zip'
    with zipfile.ZipFile(archive, 'w') as zf:
        for name, value in contents.items():
            zf.writestr(name, value)
    monkeypatch.setattr(prepare_inputs, 'CSV_HASHES', {name: digest(value) for name, value in contents.items()})
    monkeypatch.setattr(prepare_inputs, 'ARCHIVE_SHA256', prepare_inputs.file_sha256(archive))
    monkeypatch.setattr(prepare_inputs, 'AUTHOR_HASHES', {'utils.py': digest(b'utils'), 'ssf.py': digest(b'ssf')})
    (author_dir / 'utils.py').write_bytes(b'utils')
    (author_dir / 'ssf.py').write_bytes(b'ssf')
    prepare_inputs.prepare_inputs(data_dir=data_dir, author_dir=author_dir, allow_download=False)
    for name, value in contents.items():
        assert (data_dir / 'extracted' / name).read_bytes() == value
    (data_dir / 'extracted' / 'monday.csv').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum mismatch'):
        prepare_inputs.prepare_inputs(data_dir=data_dir, author_dir=author_dir, allow_download=False)
    assert (data_dir / 'extracted' / 'monday.csv').read_bytes() == b'corrupt'


def test_download_verifies_before_moving_into_place(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_inputs.urllib.request, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'payload'))
    target = tmp_path / 'input'
    with pytest.raises(ValueError, match='checksum mismatch'):
        prepare_inputs.download('https://example.invalid', target, digest(b'other'))
    assert not target.exists() and not (tmp_path / 'input.download-part').exists()
    prepare_inputs.download('https://example.invalid', target, digest(b'payload'))
    assert target.read_bytes() == b'payload'


def test_reproduce_runs_main_comparison_then_paired_baseline(tmp_path, monkeypatch):
    config = tmp_path / 'config.yaml'
    config.write_text('test: true\n', encoding='utf-8')
    output = tmp_path / 'reproduction'
    commands = []
    monkeypatch.setattr(reproduce, 'verify_runtime', lambda: {'gpu': 'synthetic'})
    monkeypatch.setattr(reproduce, 'prepare_inputs', lambda **kwargs: None)
    monkeypatch.setattr(reproduce.subprocess, 'run', lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(sys, 'argv', ['reproduce', '--config', str(config), '--output-root', str(output), '--offline'])
    reproduce.main()
    assert [command[3] for command in commands] == ['scripts.run_12h', 'scripts.run_fresh_retrain']
    assert commands[1][-2:] == ['--reference-root', str(output / '12h-experiment')]
    assert json.loads((output / 'reproduction-manifest.json').read_text())['runtime']['gpu'] == 'synthetic'


def test_preflight_does_not_launch_experiment(tmp_path, monkeypatch):
    config = tmp_path / 'config.yaml'
    config.write_text('test: true\n', encoding='utf-8')
    output = tmp_path / 'out'
    monkeypatch.setattr(reproduce, 'verify_runtime', lambda: {})
    monkeypatch.setattr(reproduce, 'prepare_inputs', lambda **kwargs: None)
    monkeypatch.setattr(reproduce.subprocess, 'run', lambda *args, **kwargs: pytest.fail('experiment was started'))
    monkeypatch.setattr(sys, 'argv', ['reproduce', '--config', str(config), '--output-root', str(output), '--check-only'])
    reproduce.main()
    assert not output.exists()


def test_resume_requires_matching_reproduction_manifest(tmp_path, monkeypatch):
    config = tmp_path / 'config.yaml'
    config.write_text('test: true\n', encoding='utf-8')
    output = tmp_path / 'out'
    monkeypatch.setattr(reproduce, 'verify_runtime', lambda: {})
    monkeypatch.setattr(reproduce, 'prepare_inputs', lambda **kwargs: None)
    monkeypatch.setattr(sys, 'argv', ['reproduce', '--config', str(config), '--output-root', str(output), '--resume'])
    with pytest.raises(FileNotFoundError, match='no existing reproduction manifest'):
        reproduce.main()
    assert not output.exists()
    output.mkdir()
    (output / 'reproduction-manifest.json').write_text(json.dumps({'config_sha256': 'wrong'}))
    with pytest.raises(ValueError, match='configuration changed'):
        reproduce.main()
