import os, sys, time, glob, re
import numpy as np
from astropy.table import Table

def data_dir():

    dat_dirs = ['/storage/home/axg6018/research/']

    for _dir in dat_dirs:
        if os.path.isdir(_dir): return _dir

def run_params(pycmd, log_dir='log', acc='cr', part='sla-prio',
               i=0, jobname='p', days=7, hours=0, env='prospector39',
               mem='4G', cpus=1):

    jname = f"{jobname}_{i}"
    ts = time.strftime("%y%b%d-%H.%M", time.localtime())
    wall = f"{int(days)}-{int(hours):02d}:00:00"

    if acc == 'bc':
        account   = "jql6565_bc"
        partition = part
        qos       = None
    elif acc == 'sc':
        account   = "jql6565_sc_default"
        partition = "sla-prio"
        qos       = "reserved"
    elif acc == 'cr':
        account   = "jql6565_cr_default"
        partition = part
        qos       = None
    else:
        account   = "open"
        partition = part
        qos       = None

    header_lines = [
        "#!/bin/bash -l",
        f"#SBATCH --account={account}",
    ]
    if partition:
        header_lines.append(f"#SBATCH --partition={partition}")
    if qos:
        header_lines.append(f"#SBATCH --qos={qos}")
    header_lines += [
        f"#SBATCH --time={wall}",
        "#SBATCH --nodes=1",
        f"#SBATCH --cpus-per-task={int(cpus)}",
        f"#SBATCH --mem={mem}",
        f"#SBATCH --job-name={jname[:16]}",
        f"#SBATCH --output={log_dir}/{jname}_{ts}.out",
        f"#SBATCH --error={log_dir}/{jname}_{ts}.err",
        ""
    ]
    header = "\n".join(header_lines)

    PYTHON = f"/storage/work/axg6018/.conda/envs/{env}/bin/python"

    body = "\n".join([
        'now=$(date +"%T")',
        'echo "start time ... $now"',
        "",
        f'echo "Python: {PYTHON}"',
        f'{PYTHON} -c "import sys; print(sys.executable)"',
        f'{PYTHON} -c "import sedpy; print(sedpy.__file__)"',
        "",
        "cd /storage/home/axg6018/research/prospector_catalog_agrim",
        pycmd.replace("python ", f"{PYTHON} "),
        "",
        'now=$(date +"%T")',
        'echo "end time ... $now"',
        ""
    ])

    txt = header + body

    slurm_fn = f"_params_{jname}_{ts}.slurm"
    with open(slurm_fn, "w") as f:
        f.write(txt)

    os.system(f"sbatch {slurm_fn}")
    os.remove(slurm_fn)
    return None


if __name__ == '__main__':
    
    ver = 'LW_Kf444w'
    spsver = 'spsv0.0'

    ################################## step 1. sed fit ####################################

    catalog = 'UNCOVER_v5.5-setC_LW_SUPER_CATALOG_mMIRI_v0.4.fits'
    catalog_path = '../phot_catalog/' + catalog
    cat = Table.read(catalog_path)

#     h5dir  = os.path.expanduser('~/../../group/jql6565/default/agupta/chains_miri')
#     outdir = h5dir
    logdir = os.path.expanduser('~/../../group/jql6565/default/agupta/logs_miri')
# #     os.makedirs(outdir, exist_ok=True)
# #     os.makedirs(logdir, exist_ok=True)

#     # 1) Specify your target ID and find its row index in the catalog
#     target_id = 29599  # <-- Replace with your object ID
#     matches = np.where(cat['id'] == target_id)[0]

#     if len(matches) == 0:
#         raise ValueError(f"ID {target_id} not found in {catalog}")

#     row_idx = int(matches[0])
#     idx0 = row_idx
#     idx1 = row_idx + 1

#     # 2) Build the command for this single object
#     script = (
#         'uncover_gen1_parrot_phisfhzspec_params.py'
#         if 'zspec' in catalog
#         else 'uncover_gen1_parrot_phisfh_params.py'
#     )
#     cmd = f"python {script} --catalog {catalog_path} --idx0 {idx0} --idx1 {idx1} --outdir {outdir}"

#     print(f"Submitting ID {target_id} (row {row_idx}):\n{cmd}")

#     # 3) Submit one job
#     run_params(
#         cmd,
#         jobname=f'mb_id{target_id}',
#         log_dir=logdir,
#         part='basic',
#         i=0,
#         days=1,
#         env='prospector39',
#         cpus=1
#     )


    ################################ step 2. post-processing ################################

    wtime = 48
    catalog = 'UNCOVER_v5.5-setC_LW_SUPER_CATALOG_mMIRI_v0.4.fits'
    catalog_path = '../phot_catalog/' + catalog

    sps = 'parrot'
    if 'zspec' in catalog:
        indir = 'chains_parrot_zspec_{}_{}'.format(ver, spsver)
        prior = 'phisfhzspec'
    else:
        indir = os.path.expanduser('~/../../group/jql6565/default/agupta/chains_miri')
        prior = 'phisfh'

    run = 'std'
    
#     outdir = os.path.expanduser('~/../../group/jql6565/default/agupta/postproc_miri')
    
#     if not os.path.exists(outdir):
#         os.makedirs(outdir)
#         print("new output directory created:", outdir)
    logdir = os.path.expanduser('~/../../group/jql6565/default/agupta/logs_miri')
#     if not os.path.exists(logdir):
#         os.makedirs(logdir)
#         print("new log directory created:", logdir)

# #     acc = 'open'

# #     ids_file  = os.path.expanduser('~/../../group/jql6565/default/agupta/object_ids.txt') # can also pass a .txt file that contains the ids of the sources that need to perform the post-processing on

#     ## have to be matched to that in postprocess_parrot_wrap.py
#     n_split_arr = 1  # number of array chunks (NOT cores)

#     for i in range(n_split_arr):
#         cmd = (
#             "python postprocess_parrot_wrap.py "
#             f"--prior {prior} --fit fid "
#             f"--catalog {catalog_path} --indir {indir} --outdir {outdir} "
#             f"--narr {n_split_arr} --iarr {i}"
#         )
#         if i == 0:
#             print(cmd)

#         run_params(
#             cmd,
#             log_dir=logdir,
#             part='basic',  # or whatever you want
#             i=i,
#             jobname='p',
#             days=3, hours=0,  # 48 hours
#             env='prospector39',
#             mem='4G',
#             cpus=1
#         )
#         time.sleep(0.05)



    ########################## step 3. parse individual results into summary files ##########################

    prior = 'phisfh' # prospector-beta mass + sfh priors
    indir = os.path.expanduser('~/../../group/jql6565/default/agupta/postproc_miri')
    outdir = os.path.expanduser('~/../../group/jql6565/default/agupta/postproc_miri')

    # saves posterior moments
    _cmd = 'python save_perc.py --indir {} --outdir {} --prior phisfh --catalog {}'.format(indir, outdir, catalog_path)
    print(_cmd)
    run_params(_cmd, jobname='perc', log_dir=logdir, acc='sc', i=0, days=1, env='prospector39', mem='32G')

#     saves transformed chains (i.e., those published in the data release)
    _cmd = 'python save_chain.py --indir {} --outdir {} --prior phisfh'.format(indir, outdir)
    print(_cmd)
    run_params(_cmd, jobname='chain', log_dir=logdir, acc='sc', i=0, days=1, env='prospector39', mem='64G')

    # saves zred, total_mass, logsfr_ratios
    _cmd = 'python save_chain_untrans.py --indir {} --outdir {} --prior phisfh'.format(indir, outdir)
    print(_cmd)
    run_params(_cmd, jobname='chainu', log_dir=logdir, acc='sc', i=0, days=1, env='prospector39', mem='32G')
    
    _cmd = 'python save_sfh.py --indir {} --outdir {} --prior phisfh'.format(indir, outdir)
    print(_cmd)
    run_params(_cmd, jobname='sfh', log_dir=logdir, acc='sc', i=0, days=1, env='prospector39', mem='32G')
    
    _cmd = (
        "python save_spec.py "
        f"--indir {indir} --outdir {outdir} "
        f"--prior phisfh --catalog {catalog_path} "
        "--skip_all_arrays"
    )
    print(_cmd)
    run_params(_cmd, jobname='spec', log_dir=logdir, acc='sc', i=0, days=1, env='prospector39', mem='64G')
