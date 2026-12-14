"""save_chain.py
Creates a combined *_chains_*.npz from individual per-object _unw_phisfh.npz files.

Memory fix: instead of accumulating all objects in RAM before saving, we write
incremental checkpoint .npz files every CHUNK_SIZE objects and only keep the
current chunk in memory. A final merge step concatenates the chunks.

Other fixes:
  - mips24_maggies, fuvv_color, uvj_color are optional (NaN fallback for older files)
"""

import os
import gc
import glob
import time
import numpy as np

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--prior',      type=str, default='phisfh')
parser.add_argument('--indir',      type=str, default='chains_parrot')
parser.add_argument('--outdir',     type=str, default='results')
parser.add_argument('--chunk_size', type=int, default=2000,
                    help='Objects per incremental checkpoint file')
args = parser.parse_args()
print(args)

which_prior = args.prior
_indir      = args.indir
CHUNK_SIZE  = args.chunk_size

REQUIRED_KEYS = [
    'zred', 'total_mass', 'stellar_mass', 'logzsol', 'mwa',
    'sfr10', 'sfr30', 'sfr100',
    'ssfr10', 'ssfr30', 'ssfr100',
    'dust2', 'dust_index', 'dust1_fraction',
    'log_fagn', 'log_agn_tau', 'gas_logz',
    'duste_qpah', 'duste_umin', 'log_duste_gamma',
]
OPTIONAL_SCALAR_KEYS = ['mips24_maggies', 'fuvv_color']
OPTIONAL_ARRAY_KEYS  = [('uvj_color', 4)]
ALL_KEYS = REQUIRED_KEYS + OPTIONAL_SCALAR_KEYS + [k for k, _ in OPTIONAL_ARRAY_KEYS]

foo = os.path.basename(os.path.normpath(_indir))
if foo.endswith('/'): foo = foo[:-1]

sname = os.path.join(args.outdir,
                     'chains_{}_{}.npz'.format(args.prior, foo))
print('final output:', sname)

# ── collect matching files ────────────────────────────────────────────────────
suffix    = 'unw_{}.npz'.format(which_prior)
all_files = sorted(f for f in os.listdir(_indir) if f.endswith(suffix))
print(f'Found {len(all_files)} files')

# ── helpers ───────────────────────────────────────────────────────────────────
def extract_columns(chains, n):
    cols = [
        chains['zred'],
        chains['total_mass'],
        chains['stellar_mass'],
        chains['logzsol'],
        chains['mwa'],
        chains['sfr'][:, 0], chains['sfr'][:, 1], chains['sfr'][:, 2],
        chains['ssfr'][:, 0], chains['ssfr'][:, 1], chains['ssfr'][:, 2],
        chains['dust2'],
        chains['dust_index'],
        chains['dust1_fraction'],
        chains['log_fagn'],
        chains['log_agn_tau'],
        chains['gas_logz'],
        chains['duste_qpah'],
        chains['duste_umin'],
        chains['log_duste_gamma'],
    ]
    for key in OPTIONAL_SCALAR_KEYS:
        cols.append(np.asarray(chains[key]) if key in chains
                    else np.full(n, np.nan))
    for key, width in OPTIONAL_ARRAY_KEYS:
        cols.append(np.asarray(chains[key]) if key in chains
                    else np.full((n, width), np.nan))
    return cols


def build_chain_array(cols, n):
    arr = np.empty((n, len(ALL_KEYS)), dtype=object)
    for j, col in enumerate(cols):
        col = np.asarray(col)
        if col.ndim == 1:
            arr[:, j] = col
        else:
            arr[:, j] = list(col)
    return arr


def save_chunk(chunk_idx, ids, chains):
    path = os.path.join(args.outdir,
                        f'_chunk_{args.prior}_{chunk_idx:04d}.npz')
    np.savez(path,
             objid  = np.array(ids),
             chains = np.array(chains, dtype=object),
             theta_labels = np.array(ALL_KEYS))
    return path


# ── main loop — process in chunks ────────────────────────────────────────────
chunk_files  = []
chunk_ids    = []
chunk_chains = []
chunk_idx    = 0
cnt          = 0
missed       = []

n_total = len(all_files)
print(f'Processing {n_total} files in chunks of {CHUNK_SIZE} ...', flush=True)
t_start = time.time()

for file_i, this_file in enumerate(all_files):
    mid    = int(this_file.split('_')[1])
    _ffile = os.path.join(_indir, this_file)

    try:
        dat    = np.load(_ffile, allow_pickle=True)
        chains = dat['chains'][()]
        n      = len(chains['zred'])
        cols   = extract_columns(chains, n)
        arr    = build_chain_array(cols, n)

        chunk_ids.append(mid)
        chunk_chains.append(arr)
        cnt += 1

        del dat, chains, cols, arr
        gc.collect()

    except Exception as e:
        print(f'  [MISSED] {this_file}: {e}', flush=True)
        missed.append(this_file)
        continue

    # progress every 500 objects
    if cnt % 500 == 0:
        elapsed = time.time() - t_start
        rate    = cnt / elapsed if elapsed > 0 else 0
        eta_s   = (n_total - file_i) / rate if rate > 0 else float('nan')
        print(f'  [{cnt}/{n_total}] objects loaded | '
              f'{elapsed/60:.1f} min elapsed | '
              f'ETA ~{eta_s/60:.1f} min | '
              f'missed so far: {len(missed)}',
              flush=True)

    # flush chunk to disk
    if len(chunk_ids) >= CHUNK_SIZE:
        path = save_chunk(chunk_idx, chunk_ids, chunk_chains)
        print(f'  [CHUNK {chunk_idx}] {len(chunk_ids)} objects flushed → {path} '
              f'| {time.strftime("%H:%M:%S")}', flush=True)
        chunk_files.append(path)
        chunk_idx   += 1
        chunk_ids    = []
        chunk_chains = []
        gc.collect()

# flush remainder
if chunk_ids:
    path = save_chunk(chunk_idx, chunk_ids, chunk_chains)
    print(f'  [CHUNK {chunk_idx}] {len(chunk_ids)} objects flushed → {path} '
          f'(final chunk) | {time.strftime("%H:%M:%S")}', flush=True)
    chunk_files.append(path)
    del chunk_ids, chunk_chains
    gc.collect()

print(f'\nAll chunks written: {len(chunk_files)} files, '
      f'{cnt} objects, {len(missed)} missed | '
      f'total time: {(time.time()-t_start)/60:.1f} min', flush=True)

# ── streaming merge via h5py — never loads all chunks into RAM at once ────────
# The npz format requires the full array in memory to write. Instead we write
# an HDF5 file using resizable datasets, appending one chunk at a time.
# The output is sname.replace('.npz', '.h5') — update downstream loaders with:
#   import h5py
#   with h5py.File(sname_h5, 'r') as f:
#       objid        = f['objid'][:]
#       chains       = f['chains'][:]          # loads everything — use slices for subsets
#       theta_labels = f['theta_labels'][:].astype(str)
#
# For per-object access (e.g. corner plots):
#   with h5py.File(sname_h5, 'r') as f:
#       idx   = np.where(f['objid'][:] == objid)[0][0]
#       chain = f['chains'][idx]   # only reads one row

try:
    import h5py
except ImportError:
    raise ImportError(
        'h5py is required for streaming merge. '
        'Install with: pip install h5py --break-system-packages'
    )

sname_h5 = sname.replace('.npz', '.h5')
print(f'\n=== Streaming merge → {sname_h5} ===', flush=True)
print(f'  Scanning {len(chunk_files)} chunk files for shape info ...', flush=True)

# first pass: get total object count and chain shape from chunk files
total_obj  = sum(int(np.load(p, allow_pickle=True)['objid'].shape[0])
                 for p in chunk_files)
sample_chunk = np.load(chunk_files[0], allow_pickle=True)
n_samples    = int(sample_chunk['chains'].shape[1])  # samples per object
n_keys       = len(ALL_KEYS)
print(f'  total objects: {total_obj}, '
      f'samples per object: {n_samples}, keys: {n_keys}', flush=True)
print(f'  Pre-allocating HDF5 dataset on disk ...', flush=True)

with h5py.File(sname_h5, 'w') as hf:
    # pre-allocate full-size datasets — no resizing needed, avoids fragmentation
    ds_objid  = hf.create_dataset('objid',  shape=(total_obj,),
                                  dtype='int64')
    ds_chains = hf.create_dataset('chains', shape=(total_obj, n_samples, n_keys),
                                  dtype='float64',
                                  chunks=(min(100, total_obj), n_samples, n_keys),
                                  compression='gzip', compression_opts=4)
    hf.create_dataset('theta_labels',
                      data=np.array(ALL_KEYS, dtype='S64'))
    hf.create_dataset('missed',
                      data=np.array(missed, dtype='S256'))

    cursor  = 0
    t_merge = time.time()
    print(f'  Starting merge at {time.strftime("%H:%M:%S")} ...', flush=True)

    for i_chunk, path in enumerate(chunk_files):
        t_chunk = time.time()
        c      = np.load(path, allow_pickle=True)
        ids    = c['objid']
        chains_chunk = c['chains']

        n_c = len(ids)
        chains_float = np.zeros((n_c, n_samples, n_keys), dtype='float64')
        for obj_i in range(n_c):
            for key_j in range(n_keys):
                val = chains_chunk[obj_i, :, key_j]
                try:
                    v = np.asarray(val, dtype='float64')
                    if v.ndim == 0:
                        chains_float[obj_i, :, key_j] = float(v)
                    else:
                        chains_float[obj_i, :, key_j] = v
                except Exception:
                    chains_float[obj_i, :, key_j] = np.nan

        ds_objid[cursor:cursor + n_c]  = ids
        ds_chains[cursor:cursor + n_c] = chains_float
        cursor += n_c

        del c, ids, chains_chunk, chains_float
        gc.collect()

        chunk_time = time.time() - t_chunk
        total_elapsed = time.time() - t_merge
        eta = (total_elapsed / cursor) * (total_obj - cursor) if cursor > 0 else 0
        print(f'  [MERGE {i_chunk+1}/{len(chunk_files)}] '
              f'{cursor}/{total_obj} objects written | '
              f'chunk took {chunk_time:.1f}s | '
              f'ETA ~{eta/60:.1f} min | '
              f'{time.strftime("%H:%M:%S")}',
              flush=True)

print(f'\nHDF5 write complete: {cursor} objects | '
      f'total merge time: {(time.time()-t_merge)/60:.1f} min', flush=True)

# clean up chunk files
for path in chunk_files:
    os.remove(path)

print('length:', cnt)
print('missed:', len(missed))
print('saved to', sname_h5)