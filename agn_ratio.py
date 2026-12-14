import os
import numpy as np
import matplotlib.pyplot as plt

import prospect.io.read_results as reader
import utils_unit as ut_u
import mu_from_maps as lens_mu

# --------------------------------------------------
# same theta index helper
# --------------------------------------------------
def theta_dict_from_run(fit):
    if fit == "fid":
        theta = [
            "zred", "total_mass", "logzsol",
            "logsfr_ratios_1", "logsfr_ratios_2", "logsfr_ratios_3",
            "logsfr_ratios_4", "logsfr_ratios_5", "logsfr_ratios_6",
            "dust2", "dust_index", "dust1_fraction",
            "log_fagn", "log_agn_tau", "gas_logz",
            "duste_qpah", "duste_umin", "log_duste_gamma"
        ]

    elif fit == "fsps_sfhgas":
        theta = [
            "zred", "total_mass", "logzsol",
            "logsfr_ratios_1", "logsfr_ratios_2", "logsfr_ratios_3",
            "logsfr_ratios_4", "logsfr_ratios_5", "logsfr_ratios_6",
            "dust2", "dust_index", "dust1_fraction",
            "log_fagn", "log_agn_tau", "gas_logz",
            "duste_qpah", "duste_umin", "log_duste_gamma", "gas_logu"
        ]

    else:
        raise ValueError("wrong fit specified")

    return dict(zip(theta, np.arange(len(theta))))


# --------------------------------------------------
# fast AGN diagnostic
# --------------------------------------------------
def run_fast_agn_test(
    h5_fname,
    objid,
    fit,
    mod_fsps,
    sps,
    output_folder,
    sample_mode="ml",   # "ml" or "five"
):
    os.makedirs(output_folder, exist_ok=True)

    print("reading:", h5_fname)
    res, obs, _ = reader.results_from(h5_fname, dangerous=False)

    theta_index = theta_dict_from_run(fit)
    i_logfagn = theta_index["log_fagn"]
    i_zred = theta_index["zred"]

    chain = res["chain"]

    # --------------------------------------------------
    # choose deterministic samples
    # --------------------------------------------------
    ml_idx = chain.shape[0] - 1

    if sample_mode == "ml":
        sub_idx = np.array([ml_idx], dtype=int)

    elif sample_mode == "five":
        sub_idx = np.linspace(0, ml_idx - 1, 5, dtype=int)
        sub_idx = np.append(sub_idx, ml_idx)

    else:
        raise ValueError("sample_mode must be 'ml' or 'five'")

    print("using sub_idx:", sub_idx)

    spec_m5_all = []
    spec_m10_all = []
    phot_m5_all = []
    phot_m10_all = []
    mu_all = []
    zred_all = []
    wave_obs_all = []

    for j, idx in enumerate(sub_idx):
        theta_base = chain[idx].copy()

        theta_m5 = theta_base.copy()
        theta_m10 = theta_base.copy()

        theta_m5[i_logfagn] = -5.0
        theta_m10[i_logfagn] = -10.0

        spec_m5, phot_m5, sm_m5 = mod_fsps.predict(theta_m5, sps=sps, obs=obs)
        spec_m10, phot_m10, sm_m10 = mod_fsps.predict(theta_m10, sps=sps, obs=obs)

        zred = theta_base[i_zred]

        mu = lens_mu.scale_mu(
            zred=zred,
            px=obs["x_lensmap"],
            py=obs["y_lensmap"],
            verbose=False
        )

        spec_m5_all.append(spec_m5 * mu)
        spec_m10_all.append(spec_m10 * mu)
        phot_m5_all.append(phot_m5 * mu)
        phot_m10_all.append(phot_m10 * mu)
        mu_all.append(mu)
        zred_all.append(zred)
        wave_obs_all.append(sps.wavelengths * (1 + zred))

        good_spec = (
            np.isfinite(spec_m5) &
            np.isfinite(spec_m10) &
            (spec_m5 > 0) &
            (spec_m10 > 0)
        )

        ratio = spec_m10[good_spec] / spec_m5[good_spec]

        print(f"\nSample {j}, chain index {idx}")
        print(f"  original log_fagn = {theta_base[i_logfagn]:.4f}")
        print(f"  zred = {zred:.4f}, mu = {mu:.3f}")
        print(f"  median |ratio - 1| = {np.nanmedian(np.abs(ratio - 1)):.3e}")
        print(f"  95th pct |ratio - 1| = {np.nanpercentile(np.abs(ratio - 1), 95):.3e}")
        print(f"  max abs spec diff = {np.nanmax(np.abs(spec_m10 - spec_m5)):.3e}")

    spec_m5_all = np.array(spec_m5_all)
    spec_m10_all = np.array(spec_m10_all)
    phot_m5_all = np.array(phot_m5_all)
    phot_m10_all = np.array(phot_m10_all)
    mu_all = np.array(mu_all)
    zred_all = np.array(zred_all)
    wave_obs_all = np.array(wave_obs_all)

    save_name = os.path.join(output_folder, f"id_{objid}_agn_fast_test.npz")

    np.savez(
        save_name,
        objid=objid,
        sub_idx=sub_idx,
        zred_all=zred_all,
        mu_all=mu_all,
        wave_rest=sps.wavelengths,
        wave_obs_all=wave_obs_all,
        spec_m5_all=spec_m5_all,
        spec_m10_all=spec_m10_all,
        phot_m5_all=phot_m5_all,
        phot_m10_all=phot_m10_all,
    )

    print("\nsaved:", save_name)
    return save_name


# --------------------------------------------------
# plotting helper
# --------------------------------------------------
def plot_agn_ratio(npz_file, sample=0):
    f = np.load(npz_file, allow_pickle=True)

    wave_rest_um = f["wave_rest"] / 1e4

    spec_m5 = f["spec_m5_all"][sample]
    spec_m10 = f["spec_m10_all"][sample]

    good = (
        np.isfinite(spec_m5) &
        np.isfinite(spec_m10) &
        (spec_m5 > 0) &
        (spec_m10 > 0)
    )

    ratio = spec_m10[good] / spec_m5[good]

    plt.figure(figsize=(7, 5))
    plt.plot(wave_rest_um[good], ratio)
    plt.axhline(1.0, color="k", ls="--", lw=1)
    plt.xscale("log")
    plt.xlim(0.05, 50)
    plt.ylim(0.95, 1.05)
    plt.xlabel(r"Rest-frame wavelength [$\mu$m]")
    plt.ylabel(r"$F_\nu(\log f_{\rm AGN}=-10) / F_\nu(\log f_{\rm AGN}=-5)$")
    plt.title(f"AGN-only test, sample {sample}")
    plt.tight_layout()
    plt.show()

    print("median |ratio - 1|:", np.nanmedian(np.abs(ratio - 1)))
    print("95th pct |ratio - 1|:", np.nanpercentile(np.abs(ratio - 1), 95))