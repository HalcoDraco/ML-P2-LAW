#!/usr/bin/env python3
"""Share trajectory recordings (raw_data/) between teammates: list, export, import.

raw_data/ is not in git (recordings reach hundreds of MB). Instead, recordings travel as
.tar.gz archives made by this script:

  recordings.py list                                  # local recordings, with their ids
  recordings.py export sudoku-hard/steps256_T1_...    # one (or several) recordings
  recordings.py export --all                          # every recording
  recordings.py import FILE.tar.gz [FILE2 ...]        # add the ones you don't have yet

A recording is any folder under raw_data/ that holds meta.json and metrics.npz (the same rule
as build_dashboard.py). Its **id** is a sha256 over the names and contents of all its files, so
two copies of the same experiment have the same id wherever they live and whatever the folder is
called.

Import is additive only. It never deletes or overwrites anything:
  - a recording whose id already exists locally (under any path) is skipped;
  - a new recording goes to raw_data/<its path in the archive>; if that folder already exists
    with different content, it goes to raw_data/<path>__<first 8 chars of its id> instead.
Every file is checked against the archive's manifest (sha256) before it is moved into place, and
each recording is moved in with a single rename, so an interrupted import leaves no partial folder.

Only the standard library is used: any python3 >= 3.8 runs it, no venv needed.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent.parent  # experiments_pablo/
RAW = HERE / 'raw_data'
EXPORTS = HERE / 'exports'
FORMAT = 'law-recordings/1'
MANIFEST = 'manifest.json'
PREFIX = 'recordings'  # archive layout: manifest.json, recordings/<path>/<files>


# ----------------------------------------------------------------------------- hashing

def file_sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def recording_files(d):
  """Relative POSIX names of the files of recording folder d (hidden files skipped), sorted."""
  out = []
  for root, dirs, files in os.walk(d):
    dirs[:] = sorted(x for x in dirs if not x.startswith('.'))
    for name in files:
      if not name.startswith('.'):
        out.append((Path(root) / name).relative_to(d).as_posix())
  return sorted(out)


def recording_id(file_hashes):
  """Id of a recording from {relative name: sha256}: independent of where the folder lives."""
  h = hashlib.sha256()
  for name in sorted(file_hashes):
    h.update(f'{file_hashes[name]}  {name}\n'.encode())
  return h.hexdigest()


def describe(d):
  """{'path', 'id', 'files': {name: {'sha256', 'bytes'}}} of the recording folder d."""
  files = {name: {'sha256': file_sha256(d / name), 'bytes': (d / name).stat().st_size}
           for name in recording_files(d)}
  return {'id': recording_id({k: v['sha256'] for k, v in files.items()}), 'files': files}


def find_recordings(raw=None):
  """Recording folders under raw (default RAW) with meta.json + metrics.npz; hidden folders skipped."""
  raw = raw or RAW
  if not raw.is_dir():
    return []
  found = []
  for root, dirs, files in os.walk(raw, followlinks=True):
    dirs[:] = sorted(x for x in dirs if not x.startswith('.'))
    if 'meta.json' in files and 'metrics.npz' in files:
      found.append(Path(root))
  return sorted(found)


def local_index(raw=None):
  """{id: relative path} of the local recordings."""
  raw = raw or RAW
  index = {}
  for d in find_recordings(raw):
    index.setdefault(describe(d)['id'], d.relative_to(raw).as_posix())
  return index


def human(n):
  for unit in ('B', 'KB', 'MB', 'GB'):
    if n < 1000 or unit == 'GB':
      return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
    n /= 1000


# ----------------------------------------------------------------------------- list

def cmd_list(args):
  recs = find_recordings()
  if not recs:
    print(f'no recordings under {RAW}')
    return
  rows = []
  for d in recs:
    info = describe(d)
    try:
      meta = json.load(open(d / 'meta.json'))
    except (OSError, json.JSONDecodeError):
      meta = {}
    rows.append((d.relative_to(RAW).as_posix(), info['id'][:12],
                 human(sum(f['bytes'] for f in info['files'].values())),
                 str(meta.get('num_problems', '?')), str(meta.get('steps', '?'))))
  head = ('recording (raw_data/...)', 'id', 'size', 'problems', 'steps')
  w = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
  for r in [head] + rows:
    print('  '.join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip())


# ----------------------------------------------------------------------------- export

def resolve(spec, recs):
  """A recording folder from a path (relative to raw_data/ or the cwd), a unique path suffix
  or substring, or an id prefix."""
  for cand in (RAW / spec, Path(spec)):
    cand = cand.resolve()
    if cand in recs:
      return cand
  rels = {d: d.relative_to(RAW).as_posix() for d in recs}
  spec_s = spec.strip('/')
  for test in (lambda r: r.endswith('/' + spec_s) or r == spec_s, lambda r: spec_s in r):
    hits = [d for d, r in rels.items() if test(r)]
    if len(hits) == 1:
      return hits[0]
    if len(hits) > 1:
      raise SystemExit(f'"{spec}" matches several recordings: ' + ', '.join(rels[d] for d in hits))
  if len(spec_s) >= 6 and all(c in '0123456789abcdef' for c in spec_s):
    hits = [d for d in recs if describe(d)['id'].startswith(spec_s)]
    if len(hits) == 1:
      return hits[0]
  raise SystemExit(f'no recording matches "{spec}" (see: recordings.py list)')


def cmd_export(args):
  recs = [d.resolve() for d in find_recordings()]
  if not recs:
    raise SystemExit(f'no recordings under {RAW}')
  if args.all:
    if args.recordings:
      raise SystemExit('give either --all or recording names, not both')
    chosen = recs
  elif args.recordings:
    chosen = sorted({resolve(s, recs) for s in args.recordings})
  else:
    raise SystemExit('say what to export: one or more recordings, or --all')

  if args.output:
    out = Path(args.output)
  else:
    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S')
    name = 'all' if args.all else (chosen[0].name if len(chosen) == 1 else f'{len(chosen)}runs')
    out = EXPORTS / f'recordings_{name}_{stamp}.tar.gz'
  if out.exists():
    raise SystemExit(f'{out} already exists')
  out.parent.mkdir(parents=True, exist_ok=True)

  manifest = {'format': FORMAT, 'created': dt.datetime.now().isoformat(timespec='seconds'),
              'recordings': []}
  for d in chosen:
    info = describe(d)
    manifest['recordings'].append({'path': d.relative_to(RAW).as_posix(), **info})

  tmp = out.with_name(out.name + '.part')
  try:
    with tarfile.open(tmp, 'w:gz', compresslevel=6) as tar:
      data = json.dumps(manifest, indent=1).encode()
      ti = tarfile.TarInfo(MANIFEST)
      ti.size, ti.mtime, ti.mode = len(data), int(dt.datetime.now().timestamp()), 0o644
      tar.addfile(ti, io.BytesIO(data))
      for d, rec in zip(chosen, manifest['recordings']):
        for name in rec['files']:
          tar.add(d / name, arcname=f'{PREFIX}/{rec["path"]}/{name}', recursive=False)
        print(f'[export] {rec["path"]}  (id {rec["id"][:12]})')
    tmp.rename(out)
  finally:
    if tmp.exists():
      tmp.unlink()
  print(f'[export] {len(chosen)} recording(s) -> {out} ({human(out.stat().st_size)})')


# ----------------------------------------------------------------------------- import

def safe_rel(name):
  """A relative POSIX path without '..', or None."""
  p = PurePosixPath(name)
  if p.is_absolute() or not p.parts or any(x in ('..', '') for x in p.parts):
    return None
  return p


def import_archive(archive, index, dry_run):
  """Adds the recordings of one archive that are not in index ({id: path}). Returns counts."""
  added = skipped = failed = 0
  RAW.mkdir(parents=True, exist_ok=True)
  with tarfile.open(archive, 'r:*') as tar:
    try:
      manifest = json.load(tar.extractfile(MANIFEST))
    except (KeyError, json.JSONDecodeError, AttributeError):
      raise SystemExit(f'{archive}: no valid {MANIFEST}; not an archive made by recordings.py export')
    if manifest.get('format') != FORMAT:
      raise SystemExit(f'{archive}: unknown format {manifest.get("format")!r} (expected {FORMAT})')

    wanted = {}  # archive member name -> (recording index, file name)
    todo = []
    for rec in manifest['recordings']:
      rel = safe_rel(rec.get('path', ''))
      if rel is None or rel.parts[0].startswith('.'):
        print(f'[import] SKIP invalid path {rec.get("path")!r}')
        failed += 1
        continue
      if rec['id'] in index:
        where = index[rec['id']]
        print(f'[import] have  {rec["path"]}' + ('' if where == rec['path'] else f'  (as {where})'))
        skipped += 1
        continue
      if recording_id({k: v['sha256'] for k, v in rec['files'].items()}) != rec['id']:
        print(f'[import] SKIP {rec["path"]}: manifest id does not match its file list')
        failed += 1
        continue
      if any(safe_rel(n) is None for n in rec['files']):
        print(f'[import] SKIP {rec["path"]}: invalid file name in manifest')
        failed += 1
        continue
      todo.append(rec)
      for n in rec['files']:
        wanted[f'{PREFIX}/{rel.as_posix()}/{n}'] = (len(todo) - 1, n)

    if not todo:
      return added, skipped, failed
    if dry_run:
      for rec in todo:
        print(f'[import] would add {rec["path"]}  (id {rec["id"][:12]})')
      return len(todo), skipped, failed

    staging = Path(tempfile.mkdtemp(prefix='.import-', dir=RAW))
    try:
      for m in tar:  # one sequential pass over the (gzipped) archive
        if m.name not in wanted:
          continue
        if not m.isfile():
          continue  # only regular files are ever written; links and devices are ignored
        i, n = wanted[m.name]
        dest = staging / str(i) / n
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tar.extractfile(m) as src, open(dest, 'wb') as dst:
          shutil.copyfileobj(src, dst, 1 << 20)

      for i, rec in enumerate(todo):
        src = staging / str(i)
        problems = [n for n, f in rec['files'].items()
                    if not (src / n).is_file() or file_sha256(src / n) != f['sha256']]
        if problems or recording_files(src) != sorted(rec['files']):
          print(f'[import] SKIP {rec["path"]}: missing or corrupt files ({", ".join(problems[:3])})')
          failed += 1
          continue
        target = RAW / rec['path']
        if target.exists():
          target = RAW / f'{rec["path"]}__{rec["id"][:8]}'
        if target.exists():
          print(f'[import] SKIP {rec["path"]}: {target.relative_to(RAW)} already exists')
          failed += 1
          continue
        target.parent.mkdir(parents=True, exist_ok=True)
        src.rename(target)  # atomic: the folder appears complete or not at all
        index[rec['id']] = target.relative_to(RAW).as_posix()
        note = '' if target == RAW / rec['path'] else '  (path was taken by a different recording)'
        print(f'[import] added {target.relative_to(RAW).as_posix()}{note}')
        added += 1
    finally:
      shutil.rmtree(staging, ignore_errors=True)
  return added, skipped, failed


def cmd_import(args):
  index = local_index()
  totals = [0, 0, 0]
  for archive in args.archives:
    print(f'[import] {archive}')
    for k, v in enumerate(import_archive(Path(archive), index, args.dry_run)):
      totals[k] += v
  verb = 'would add' if args.dry_run else 'added'
  print(f'[import] {verb} {totals[0]}, already had {totals[1]}, failed {totals[2]}')
  if totals[0] and not args.dry_run:
    print('[import] rebuild the dashboard: experiments_pablo/.venv/bin/python '
          'experiments_pablo/scripts/build_dashboard.py')
  if totals[2]:
    sys.exit(1)


# ----------------------------------------------------------------------------- main

def main():
  global RAW
  p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                              formatter_class=argparse.RawDescriptionHelpFormatter,
                              epilog='\n\n'.join(__doc__.split('\n\n')[1:]))
  p.add_argument('--raw-dir', default=str(RAW), help='recordings folder (default experiments_pablo/raw_data/)')
  sub = p.add_subparsers(dest='cmd', required=True)
  sub.add_parser('list', help='list local recordings with their ids').set_defaults(func=cmd_list)

  e = sub.add_parser('export', help='write recordings to a .tar.gz archive')
  e.add_argument('recordings', nargs='*',
                 help='recordings to export: path under raw_data/ (e.g. sudoku-hard/<tag>), '
                      'a unique part of it (e.g. the tag), or an id prefix')
  e.add_argument('--all', action='store_true', help='export every recording')
  e.add_argument('-o', '--output',
                 help='archive to write (default experiments_pablo/exports/recordings_<name>_<date>.tar.gz)')
  e.set_defaults(func=cmd_export)

  i = sub.add_parser('import', help='add the recordings of archives that you do not have yet')
  i.add_argument('archives', nargs='+', help='.tar.gz archives made by "export"')
  i.add_argument('-n', '--dry-run', action='store_true', help='only say what would be added')
  i.set_defaults(func=cmd_import)

  args = p.parse_args()
  RAW = Path(args.raw_dir).resolve()
  args.func(args)


if __name__ == '__main__':
  main()
