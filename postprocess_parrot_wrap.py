"""
run_postprocess.py
==================
Array-job driver for postprocess_parrot.run_all().

Submit as a SLURM array job:
    sbatch --array=0-69 run_postprocess.sh

Or run a single array index directly:
    python run_postprocess.py --narr 70 --iarr 0 --fit fid --prior phisfh

Changes from original:
  1. Per-object try/except with logging so one failure doesn't kill the job.
  2. Lightweight .done checkpoint files so restarts skip already-finished
     objects reliably (instead of only checking for _spec .npz existence).
  3. Optional size-check on existing _spec files to catch truncated outputs
     from previously killed jobs.
  4. mod_for_prior removed from run_all() call (it was never accepted).
  5. Progress printed per-object with flush=True for SLURM log visibility.
  6. run_params trimmed to only keys that build_model/build_sps actually use.
"""

import os
import sys
import argparse
import numpy as np

import utils as ut_cwd
ddir = ut_cwd.data_dir('cwd')

import postprocess_parrot as pp

# ── argument parsing ───────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--prior',    type=str, default='phisfh')
parser.add_argument('--fit',      type=str, default='fid')
parser.add_argument('--catalog',  type=str, default='UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits')
parser.add_argument('--indir',    type=str, default='chains')
parser.add_argument('--outdir',   type=str, default='chains')
parser.add_argument('--narr',     type=int, default=70,
                    help='Total number of array jobs (splits the object list)')
parser.add_argument('--iarr',     type=int, default=0,
                    help='Index of this array job (0-indexed)')
parser.add_argument('--ids_file', type=str, default='None',
                    help='Path to a text file of object IDs to process; '
                         'if "None", discover from indir.')
parser.add_argument('--free_gas_logu', type=int, default=0,
                    help='0=False, 1=True')
parser.add_argument('--min_spec_bytes', type=int, default=10_000,
                    help='Minimum valid size (bytes) for an existing _spec.npz. '
                         'Files smaller than this are treated as truncated and reprocessed.')
args = parser.parse_args()
print(args, flush=True)

# ── model / SPS setup ─────────────────────────────────────────────────────────

run_params = {
    'free_gas_logu':    bool(args.free_gas_logu),
    'verbose':          True,
    'zcontinuous':      2,
    'compute_vega_mags': False,
    'interp_type':      'logarithmic',
    'nbins_sfh':        7,
    'sigma':            0.3,
    'df':               2,
    'agelims':          [0.0, 7.4772, 8.0, 8.5, 9.0, 9.5, 9.8, 10.0],
}


def build_model(obs=None, free_gas_logu=False, **extras):
    import params_prosp_fsps as pfile
    from prospect.models.sedmodel import PolySpecModel
    model_params, fit_order = pfile.params_fsps_phisfh(obs=obs, free_gas_logu=free_gas_logu)
    return PolySpecModel(model_params)


def build_sps_fsps(zcontinuous=2, compute_vega_mags=False, **extras):
    from prospect.sources import FastStepBasis
    return FastStepBasis(zcontinuous=zcontinuous, compute_vega_mags=compute_vega_mags)


mod_fsps = build_model(**run_params)
sps      = build_sps_fsps(**run_params)

# ── object list ───────────────────────────────────────────────────────────────

_indir  = os.path.join(ddir, args.indir)
_outdir = os.path.join(ddir, args.outdir)

if args.ids_file == 'None':
    flist = ut_cwd.finished_id(indir=_indir, prior=args.prior, dtype='_mcmc')
else:
    flist = np.loadtxt(args.ids_file, dtype=int)

groups = np.array_split(flist, args.narr)
my_ids = groups[args.iarr]

print(f'Array job {args.iarr}/{args.narr}: {len(my_ids)} objects to process',
      flush=True)


# ── checkpoint helpers ────────────────────────────────────────────────────────

def _done_path(objid):
    """Lightweight sentinel file written after successful completion."""
    return os.path.join(_outdir, f'id_{objid}_prior_{args.prior}.done')


def _spec_path(objid):
    return os.path.join(_outdir, f'id_{objid}_mcmc_{args.prior}'.replace('mcmc', 'spec') + '.npz')


def _already_done(objid):
    """
    Return True if this object has a valid .done file AND a spec file that is
    at least min_spec_bytes in size (guards against truncated outputs from
    previously killed jobs).
    """
    if not os.path.exists(_done_path(objid)):
        return False
    spec = _spec_path(objid)
    if not os.path.exists(spec):
        return False
    if os.path.getsize(spec) < args.min_spec_bytes:
        print(f'  [WARN] {objid}: spec file exists but is only '
              f'{os.path.getsize(spec)} bytes -- reprocessing.', flush=True)
        return False
    return True


def _mark_done(objid):
    open(_done_path(objid), 'w').close()


# ── main loop ─────────────────────────────────────────────────────────────────

n_done    = 0
n_skipped = 0
n_failed  = 0
failed_ids = []

for i_obj, mid in enumerate(my_ids):
    print(f'\n[{i_obj+1}/{len(my_ids)}] object {mid}', flush=True)

    if _already_done(mid):
        print(f'  skipping {mid} (already done)', flush=True)
        n_skipped += 1
        continue

    try:
        pp.run_all(
            objid=mid,
            fit=args.fit,
            prior=args.prior,
            mod_fsps=mod_fsps,
            sps=sps,
            input_folder=_indir,
            output_folder=_outdir,
            catalog_file=args.catalog,
        )
        _mark_done(mid)
        n_done += 1
        print(f'  DONE {mid}', flush=True)

    except Exception as e:
        n_failed += 1
        failed_ids.append(mid)
        # Print the full traceback so SLURM logs capture the root cause,
        # then continue to the next object rather than killing the job.
        import traceback
        print(f'  FAILED {mid}: {e}', flush=True)
        traceback.print_exc()
        continue

# ── summary ───────────────────────────────────────────────────────────────────

print(f'\n=== Array job {args.iarr} summary ===')
print(f'  Processed: {n_done}')
print(f'  Skipped (already done): {n_skipped}')
print(f'  Failed: {n_failed}')
if failed_ids:
    print(f'  Failed IDs: {failed_ids}')
    # Write failed IDs to a file so they can be resubmitted easily
    fail_log = os.path.join(_outdir, f'failed_iarr{args.iarr}_{args.prior}.txt')
    np.savetxt(fail_log, failed_ids, fmt='%d')
    print(f'  Failed IDs written to {fail_log}')