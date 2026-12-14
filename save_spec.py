"""save_spec.py
Creates a combined *_spec_*.npz from individual per-object _spec_phisfh.npz files.

Fixes vs original:
  1. IndexError: mask built from 31-band catalog arrays was applied directly to
     30-band dat['modmags_map']. The filter-alignment block now produces a
     model-length mask (mod_mask) that is used for indexing modmags_map, keeping
     the catalog-length mask (phot_mask) separate.
  2. objid_list was never appended to, so saved objid array was always empty.
     Added objid_list.append(mid) inside the loop.
"""

import os, sys, time
import numpy as np
import numpy.ma as ma
from astropy.table import Table
import prospect.io.read_results as reader

import utils as ut_cwd
import emulator as Emu

pdir = ut_cwd.data_dir(data='pirate')
multiemul_file = os.path.join(pdir, "parrot_v4_obsphot_512n_5l_24s_00z24.npy")

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--prior',   type=str, default='phisfh',
                    help='phisfh, phisfhzfixed')
parser.add_argument('--catalog', type=str,
                    default="UNCOVER_v5.0.1_LW_SUPER_CATALOG.fits")
parser.add_argument('--indir',   type=str, default='chains_parrot',
                    help='input folder storing individual per-object results')
parser.add_argument('--outdir',  type=str, default='results',
                    help='output folder for combined npz')
parser.add_argument('--skip_all_arrays', action='store_true',
                    help='Skip modspecs_all/modmags_all/zred_all/wave_obs_all '
                         'to avoid OOM. Per-object files still have full arrays.')
args = parser.parse_args()
print(args)

which_prior  = args.prior
catalog_file = args.catalog

foo = os.path.basename(os.path.normpath(args.indir))
if foo.endswith('/'):
    foo = foo[:-1]
sname = os.path.join(args.outdir,
                     'spec_{}_{}'.format(args.prior, foo) + '.npz')
print('will be saved to', sname)

perc_dir  = args.indir
chain_dir = os.path.expanduser(
    '~/../../group/jql6565/default/agupta/chains')

mdir = ''
cat  = Table.read(mdir + catalog_file)
alma = 'f_alma' in cat.colnames

filter_dict  = ut_cwd.filter_dictionary(alma=alma)
filts        = list(filter_dict.keys())
filternames  = list(filter_dict.values())

# ── output lists ──────────────────────────────────────────────────────────────
objid_list       = []
list_chi2_fsps   = []
list_spec_map    = []
list_modmag_map  = []
list_mu_map      = []
list_obsmag      = []
list_obsmag_unc  = []
list_nbands      = []
list_modspecs_perc = []
list_modmags_perc  = []
list_modspecs_all  = []
list_modmags_all   = []
list_zred_all      = []
list_wave_obs_all  = []
list_sub_idx       = []

# ── build model (needed only for obs['wave_effective']) ───────────────────────
def build_model(obs=None, emulfp=multiemul_file, **extras):
    import params_prosp_parrot as pfile
    model_params, fit_order = pfile.params_parrot_phisfh(obs=obs)
    return Emu.EmulatorBeta(model_params, fp=emulfp, obs=obs,
                            param_order=fit_order)

h5_list = ut_cwd.finished_id(indir=chain_dir, prior=which_prior,
                              dtype='mcmc', rt_fname=True, verbose=True)
h5_foo  = os.path.join(chain_dir, h5_list[0])
print('loaded h5 for model/obs:', h5_foo)
res, obs, _ = reader.results_from(h5_foo, dangerous=False)
model = build_model(obs=obs)

weff_full = obs['wave_effective']   # (n_bands_full,)

# ── chi2 helper ───────────────────────────────────────────────────────────────
def chi2(modmags, obsmags, obsunc):
    _obsunc = np.clip(obsunc, a_min=np.abs(obsmags) * 0.05, a_max=None)
    return (((modmags - obsmags) / _obsunc) ** 2).sum()

# ── main loop ─────────────────────────────────────────────────────────────────
print('scanning:', perc_dir)
all_files = os.listdir(os.path.expanduser(perc_dir))
suffix    = '_spec_{}.npz'.format(which_prior)

for this_file in sorted(all_files):
    if not this_file.endswith(suffix):
        continue

    mid = int(this_file.split('_')[1])
    dat = np.load(os.path.join(perc_dir, this_file), allow_pickle=True)

    # ── append per-sample arrays (optional keys) ──────────────────────────────
    list_spec_map.append(dat['modspec_map'])
    list_modmag_map.append(dat['modmags_map'])
    list_mu_map.append(dat['mu_map'])
    list_modspecs_perc.append(dat['modspecs_perc'])
    list_modmags_perc.append(dat['modmags_perc'])
    if not args.skip_all_arrays:
        if 'modspecs_all'  in dat: list_modspecs_all.append(dat['modspecs_all'])
        if 'modmags_all'   in dat: list_modmags_all.append(dat['modmags_all'])
        if 'zred_all'      in dat: list_zred_all.append(dat['zred_all'])
        if 'wave_obs_all'  in dat: list_wave_obs_all.append(dat['wave_obs_all'])
    if 'sub_idx' in dat: list_sub_idx.append(dat['sub_idx'])

    # FIX 1: track object ID (was missing → objid array always empty)
    objid_list.append(mid)

    # ── catalog photometry for this object ────────────────────────────────────
    _idx    = np.where(cat['id'] == mid)[0][0]
    obs_fnu = ut_cwd.get_fnu_maggies(idx=_idx, catalog=cat, filts=filts)
    obs_enu = ut_cwd.get_enu_maggies(idx=_idx, catalog=cat, filts=filts)
    list_obsmag.append(obs_fnu)
    list_obsmag_unc.append(obs_enu)

    # ── build full-length photometry mask (catalog band count) ────────────────
    phot_mask = (obs_enu > 0) & np.isfinite(obs_fnu)
    for k in range(len(obs_fnu)):
        if obs_enu[k] > 0 and obs_fnu[k] < 0:
            if obs_fnu[k] + 5 * obs_enu[k] < 0:
                phot_mask[k] = False

    # ── FIX 2: align masks/arrays to the bands actually in this npz file ──────
    n_mod = dat['modmags_map'].shape[0]

    if n_mod != len(obs_fnu):
        # The per-object npz was saved with a subset of filters.
        # Recover the model-band indices from the stored weff (if present)
        # or fall back to nearest-match against the full weff array.
        weff_mod = dat['weff'] if 'weff' in dat else weff_full[:n_mod]
        mod_idx  = np.array(
            [np.argmin(np.abs(weff_full - w)) for w in weff_mod]
        )
        obs_fnu_mod = obs_fnu[mod_idx]
        obs_enu_mod = obs_enu[mod_idx]
        # Build a model-length mask aligned to the model bands
        mod_mask    = phot_mask[mod_idx]
    else:
        obs_fnu_mod = obs_fnu
        obs_enu_mod = obs_enu
        mod_mask    = phot_mask        # already model-length

    # ── chi2 using model-length arrays throughout ─────────────────────────────
    obsmags    = obs_fnu_mod[mod_mask]
    obsunc     = obs_enu_mod[mod_mask]
    list_nbands.append(int(mod_mask.sum()))

    # dat['modmags_map'] is (n_mod,); index with mod_mask (also n_mod)
    fsps_mags  = dat['modmags_map'][mod_mask] * dat['mu_map']
    list_chi2_fsps.append(chi2(fsps_mags, obsmags, obsunc))

# ── save ──────────────────────────────────────────────────────────────────────
save_dict = dict(
    objid          = np.array(objid_list),
    obsmag         = np.array(list_obsmag),
    obsmag_unc     = np.array(list_obsmag_unc),
    modspec_map    = np.array(list_spec_map),
    modmag_map     = np.array(list_modmag_map),
    mu_map         = np.array(list_mu_map),
    modspecs_perc  = np.array(list_modspecs_perc),
    modmags_perc   = np.array(list_modmags_perc),
    chi2_fsps      = np.array(list_chi2_fsps),
    nbands         = np.array(list_nbands),
    weff           = weff_full,
)

if list_modspecs_all:  save_dict['modspecs_all']  = np.array(list_modspecs_all)
if list_modmags_all:   save_dict['modmags_all']   = np.array(list_modmags_all)
if list_zred_all:      save_dict['zred_all']      = np.array(list_zred_all)
if list_wave_obs_all:  save_dict['wave_obs_all']  = np.array(list_wave_obs_all)
if list_sub_idx:       save_dict['sub_idx']       = np.array(list_sub_idx)

np.savez(sname, **save_dict)
print('length:', len(objid_list))
print('saved to', sname)