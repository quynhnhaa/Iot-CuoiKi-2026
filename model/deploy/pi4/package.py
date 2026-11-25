"""PC-side packaging and source-sync checks for the standalone Pi runtime."""
import argparse
import hashlib
import io
import json
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path

RUNTIME_FILES=('infer.py','runtime-config.json','requirements.txt','README.md')
BUNDLE_FILES=('detector.onnx','detector_yolo11n.onnx','recognition.onnx','recognition_dinov2_small.onnx','recognition_mobileclip2_s0.onnx','defect.onnx','defect_effnet_b2.onnx','metadata.json')
PREFIX='pill-ai-pi4'


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def source_files(runtime_dir,bundle_dir):
    files={f'runtime/{name}':Path(runtime_dir)/name for name in RUNTIME_FILES}
    files.update({f'bundle/{name}':Path(bundle_dir)/name for name in BUNDLE_FILES})
    report=Path(bundle_dir)/'parity-report.json'
    if report.is_file():files['bundle/parity-report.json']=report
    return files


def snapshot(runtime_dir,bundle_dir):
    return {name:dict(sha256=sha256(path),size_bytes=path.stat().st_size)
            for name,path in source_files(runtime_dir,bundle_dir).items()}


def read_manifest(archive):
    # Manifest is the first member: no decompression of 500 MiB models needed here.
    with tarfile.open(archive,'r|gz') as tar:
        first=tar.next()
        if first is None or first.name!=f'{PREFIX}/package-manifest.json':
            raise ValueError('Legacy archive without a source manifest; rebuild required.')
        manifest=json.load(tar.extractfile(first))
    if manifest.get('format_version')!=1:raise ValueError('Unsupported package manifest.')
    return manifest


def check_sync(runtime_dir,bundle_dir,archive):
    """Compare current source hashes to the archive's build snapshot, not a hardware test."""
    try:
        manifest=read_manifest(archive)
    except (OSError,ValueError,tarfile.TarError) as error:
        return dict(up_to_date=False,changed=[str(error)])
    try:current=snapshot(runtime_dir,bundle_dir)
    except OSError as error:return dict(up_to_date=False,changed=[str(error)])
    previous=manifest['files']
    changed=[name for name in sorted(set(current)|set(previous)) if current.get(name)!=previous.get(name)]
    return dict(up_to_date=not changed,changed=changed,built_at_utc=manifest['built_at_utc'])


def check_sync_folder(stage_dir,runtime_dir,bundle_dir):
    """True-to-source check for a staged folder: manifest matches sources AND staged files match the manifest."""
    stage_dir=Path(stage_dir)
    try:
        manifest=json.loads((stage_dir/'package-manifest.json').read_text())
        if manifest.get('format_version')!=1:raise ValueError('Unsupported package manifest.')
        current=snapshot(runtime_dir,bundle_dir)
    except (OSError,ValueError) as error:
        return dict(up_to_date=False,changed=[str(error)])
    previous=manifest['files']
    changed=[name for name in sorted(set(current)|set(previous)) if current.get(name)!=previous.get(name)]
    for name,entry in previous.items():
        staged=stage_dir/name.removeprefix('runtime/')
        if not staged.is_file() or sha256(staged)!=entry['sha256']:changed.append(f'staged copy differs: {name}')
    return dict(up_to_date=not changed,changed=changed,built_at_utc=manifest['built_at_utc'])


def build_package(runtime_dir,bundle_dir,archive):
    archive=Path(archive)
    archive.parent.mkdir(parents=True,exist_ok=True)
    files=source_files(runtime_dir,bundle_dir)
    before=snapshot(runtime_dir,bundle_dir)
    manifest=dict(format_version=1,built_at_utc=datetime.now(timezone.utc).isoformat(),files=before)
    temporary=archive.with_name(archive.name+'.building')
    try:
        with tarfile.open(temporary,'w:gz',compresslevel=1) as tar:
            data=(json.dumps(manifest,indent=2)+'\n').encode()
            member=tarfile.TarInfo(f'{PREFIX}/package-manifest.json');member.size=len(data)
            tar.addfile(member,io.BytesIO(data))
            for name,path in files.items():
                relative=name.removeprefix('runtime/')
                tar.add(path,arcname=f'{PREFIX}/{relative}',recursive=False)
        if snapshot(runtime_dir,bundle_dir)!=before:
            raise RuntimeError('Sources changed during packaging. Rebuild after saving your edits.')
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def stage_folder(runtime_dir,bundle_dir,out_dir):
    """Write the same tree as the archive (manifest included) to a folder, e.g. for Hub upload.

    An existing out_dir is replaced only if a previous stage created it (has a manifest).
    """
    out_dir=Path(out_dir)
    if out_dir.exists():
        if not (out_dir/'package-manifest.json').is_file():
            raise ValueError(f'{out_dir} exists and is not a previous package folder; refusing to delete it.')
        shutil.rmtree(out_dir)
    files=source_files(runtime_dir,bundle_dir)
    before=snapshot(runtime_dir,bundle_dir)
    manifest=dict(format_version=1,built_at_utc=datetime.now(timezone.utc).isoformat(),files=before)
    out_dir.mkdir(parents=True)
    for name,path in files.items():
        target=out_dir/name.removeprefix('runtime/')
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    (out_dir/'package-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if snapshot(runtime_dir,bundle_dir)!=before:
        shutil.rmtree(out_dir)
        raise RuntimeError('Sources changed during staging. Rebuild after saving your edits.')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    runtime=Path(__file__).resolve().parent
    result=check_sync(runtime,args.bundle,args.output) if args.check else build_package(runtime,args.bundle,args.output)
    print(json.dumps(result,indent=2))
    return 1 if args.check and not result['up_to_date'] else 0


if __name__=='__main__':raise SystemExit(main())
