#!/usr/bin/env python3

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

import argparse
import yaml
import sys, os
import traceback
import json
import cProfile

# ---------------------------------------------------------------------------------------------------------------------
# Speed flags ported from dedx_soft_barrier (commits ab27ba1 / e460ea5, review_2026_09/REVIEW.md rounds 3-5).
# ALL DEFAULT OFF here, so a run without the LARND_* variables below is exactly the loss_dQdx code path (A/B baseline).
# They must be decided before jax is imported, hence at the top of this module.
#
# LARND_JAX_PERSISTENT_CACHE  (default off): on-disk JAX compilation cache.
#   =job    : a per-job dir under $LARND_JAX_CACHE_ROOT (default /sdf/scratch/neutrino/$USER/jax_job_cache), deleted at
#             exit; leftovers of killed jobs older than 2 days are swept. The eager loss re-traces every iteration and the
#             grad-transformed inner jits get new jaxprs, so the in-memory cache misses on batch revisits; the disk cache
#             (keyed by HLO hash) serves them. soft_barrier measured 13 -> 4.6 s/it with it.
#   =shared : use JAX_COMPILATION_CACHE_DIR as given (refused under /sdf/group, where a shared cache once grew to 2 TB).
# LARND_JAX_LRU=N            (default off = JAX's own 2048): size of JAX's in-memory weakref_lru_cache caches, set by an
#   import hook that rewrites the maxsize default of jax._src.util while it is imported (site-packages untouched).
#   soft_barrier: 32768 fits a 100-batch fit's working set (~25-30 k entries) -> 0.50x step time; 8192 was WORSE than the
#   default (a cache that is too small thrashes, and misses cost more the more entries are kept). Costs host RSS.
# LARND_MLIR_SHARED_CTX       (default: on iff LARND_JAX_LRU > 2048): one MLIR context per thread for all lowerings
#   instead of one per lowering. Same lowered IR, identical results; cuts host RSS (~28 -> ~7 GB) and the epoch-1
#   compile cost that a large LRU otherwise brings.
# ---------------------------------------------------------------------------------------------------------------------
_JAX_CACHE_MODE = os.environ.get('LARND_JAX_PERSISTENT_CACHE', 'off')
_JAX_CACHE_DIR_REQUESTED = os.environ.get('JAX_COMPILATION_CACHE_DIR', '')
_JAX_CACHE_DIR = ''
if _JAX_CACHE_MODE == 'shared':
    if _JAX_CACHE_DIR_REQUESTED and not _JAX_CACHE_DIR_REQUESTED.startswith('/sdf/group'):
        _JAX_CACHE_DIR = _JAX_CACHE_DIR_REQUESTED
    else:
        print("[LARND_JAX_PERSISTENT_CACHE] =shared needs JAX_COMPILATION_CACHE_DIR outside /sdf/group; using a per-job "
              "cache instead", file=sys.stderr, flush=True)
        _JAX_CACHE_MODE = 'job'
if _JAX_CACHE_MODE == 'job':
    import shutil, time, atexit, signal
    _root = os.environ.get('LARND_JAX_CACHE_ROOT', '') or os.path.join(
        '/sdf/scratch/neutrino', os.environ.get('USER', 'unknown'), 'jax_job_cache')
    _tag = '_'.join(x for x in (os.environ.get('SLURM_JOB_ID'), os.environ.get('SLURM_ARRAY_TASK_ID')) if x)
    _JAX_CACHE_DIR = os.path.join(_root, f"{_tag or 'local'}_{os.getpid()}")
    try:
        os.makedirs(_JAX_CACHE_DIR, exist_ok=True)
        for _d in os.listdir(_root):                                  # sweep leftovers of killed jobs
            _p = os.path.join(_root, _d)
            if _p != _JAX_CACHE_DIR and time.time() - os.path.getmtime(_p) > 2 * 86400:
                shutil.rmtree(_p, ignore_errors=True)
        atexit.register(shutil.rmtree, _JAX_CACHE_DIR, True)
        # SLURM sends SIGTERM at the time limit; turn it into a normal exit so atexit still runs
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    except OSError as _e:
        print(f"[LARND_JAX_PERSISTENT_CACHE] cannot use {_JAX_CACHE_DIR} ({_e}); cache disabled", file=sys.stderr, flush=True)
        _JAX_CACHE_DIR = ''
if _JAX_CACHE_DIR:
    os.environ['JAX_COMPILATION_CACHE_DIR'] = _JAX_CACHE_DIR
    print(f"[LARND_JAX_PERSISTENT_CACHE] mode={_JAX_CACHE_MODE} dir={_JAX_CACHE_DIR}", file=sys.stderr, flush=True)

_JAX_LRU = int(os.environ.get('LARND_JAX_LRU', '0') or 0)
if _JAX_LRU:
    import importlib.abc, importlib.machinery
    if 'jax' in sys.modules:
        raise RuntimeError('LARND_JAX_LRU: jax was imported before optimize.example_run; the cache size cannot be set')
    _LRU_OLD = 'def weakref_lru_cache(call: Callable, maxsize=2048,'

    class _LRULoader(importlib.abc.Loader):
        def __init__(self, origin): self.origin = origin
        def create_module(self, spec): return None
        def exec_module(self, module):
            src = open(self.origin).read()
            if src.count(_LRU_OLD) != 1:
                raise RuntimeError('LARND_JAX_LRU: jax._src.util changed, the patch does not apply')
            exec(compile(src.replace(_LRU_OLD, f'def weakref_lru_cache(call: Callable, maxsize={_JAX_LRU},'),
                         self.origin, 'exec'), module.__dict__)
            print(f'[LARND_JAX_LRU] jax weakref_lru_cache default maxsize 2048 -> {_JAX_LRU}', file=sys.stderr, flush=True)

    class _LRUFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != 'jax._src.util': return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None: spec.loader = _LRULoader(spec.origin)
            return spec
    sys.meta_path.insert(0, _LRUFinder())

import jax

if _JAX_CACHE_DIR:
    jax.config.update('jax_compilation_cache_dir', _JAX_CACHE_DIR)
    # persist ALL kernels (JAX's default skips those compiling in < 1 s, i.e. most of the small sim kernels)
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.0)

if os.environ.get('LARND_MLIR_SHARED_CTX', '1' if _JAX_LRU > 2048 else '0') == '1':
    import threading as _threading
    from jax._src.interpreters import mlir as _jax_mlir
    _make_ir_context_orig = _jax_mlir.make_ir_context
    _mlir_tls = _threading.local()

    def _make_ir_context_shared():
        ctx = getattr(_mlir_tls, 'ctx', None)
        if ctx is None:
            ctx = _mlir_tls.ctx = _make_ir_context_orig()
        return ctx
    _jax_mlir.make_ir_context = _make_ir_context_shared
    print('[LARND_MLIR_SHARED_CTX] one MLIR context per thread for all lowerings', file=sys.stderr, flush=True)

from .fit_params import GradientDescentFitter, LikelihoodProfiler, MinuitFitter, HessianCalculator, ChargeDriftDiagnostic
from .dataio import TgtTracksDataset, TracksDataset, DataLoader

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
# jax.config.update('jax_log_compiles', True)

def parse_set_params(pairs):
    if len(pairs) % 2 != 0:
        raise ValueError("Incorrect format for set_params!")
    return {pairs[2*i]: float(pairs[2*i+1]) for i in range(len(pairs)//2)}


def make_param_list(config):
    if len(config.param_list) == 1 and os.path.splitext(config.param_list[0])[1] == ".yaml":
        with open(config.param_list[0], 'r') as config_file:
            config_dict = yaml.load(config_file, Loader=yaml.FullLoader)
        for key in config_dict.keys():
            logger.info(f"Setting lr {config_dict[key]} for {key}")
        param_list = config_dict
    else:
        param_list = config.param_list
    return param_list


def main(config):
    if config.cpu_only:
        jax.config.update('jax_platform_name', 'cpu')
    else:
        jax.config.update('jax_platform_name', 'gpu')

    if config.debug_nans:
        jax.config.update("jax_debug_nans", True)
    else:
        jax.config.update("jax_debug_nans", False)

    # Append rather than overwrite so XLA_FLAGS set in the environment
    # (e.g. --xla_gpu_autotune_level=0 to skip the autotune step) survives.
    _existing_xla = os.environ.get('XLA_FLAGS', '')
    _det = '--xla_gpu_deterministic_ops=false' if config.non_deterministic else '--xla_gpu_deterministic_ops=true'
    os.environ['XLA_FLAGS'] = f"{_existing_xla} {_det}".strip()

    logger.info(f"Jax devices: {jax.devices()}")

    logger.info(f"fit label: {config.out_label}")
    logger.info(
        "Diffusion link: enabled=%s",
        bool(getattr(config, "link_diffusion", False)),
    )

    if config.lut_file == "" and config.mode == 'lut':
        return 1, 'Error: LUT file is required for mode "lut"'

    iterations = config.iterations
    max_nbatch = config.max_nbatch

    if config.resume_from is not None and config.fit_type != "chain":
        raise ValueError("--resume_from is only supported for fit_type=chain")

    # For a scan, --iterations is the number of grid points, not a batch budget,
    # so it must not cap the number of batches.
    if iterations is not None and config.fit_type != "scan":
        if max_nbatch is None or iterations < max_nbatch or max_nbatch <= 0:
            max_nbatch = iterations

    dataset_sim = TracksDataset(filename=config.input_file_sim, nevents=config.data_sz, max_nbatch=max_nbatch, random_nevents=config.random_nevents, data_seed=config.data_seed,
                            track_len_sel=config.track_len_sel, max_abs_costheta_sel=config.max_abs_costheta_sel, min_abs_segz_sel=config.min_abs_segz_sel, track_z_bound=config.track_z_bound, max_batch_len=config.max_batch_len, print_input=config.print_input, chopped=(not config.no_chop), pad=(not config.no_pad), electron_sampling_resolution=config.electron_sampling_resolution, live_selection=config.live_selection,
                            use_dedx_density=config.use_dedx_density, dedx_density_mode=config.dedx_density_mode)

    if ".np" in config.input_file_tgt:
        if not config.read_target:
            logger.warning("read_target is not activated but a ready target are provided. Changing read_target to TRUE")
            config.read_target = True
    elif ".h5" in config.input_file_tgt or ".hdf5" in config.input_file_tgt:
        if config.read_target:
            logger.warning("read_target is activated but target is provided as a simulation input. Changing read_target to FALSE")
            config.read_target = False
    if not config.read_target:
        # Get the same events for target

        dataset_target = TgtTracksDataset(filename=config.input_file_tgt, dataset_sim = dataset_sim, chopped=(not config.no_chop), pad=(not config.no_pad), electron_sampling_resolution=config.electron_sampling_resolution, print_input=config.print_input)

        # check if the track in sim and target are consistent
        if len(dataset_sim) != len(dataset_target):
            raise Exception("target and sim inputs are different in size.")

    batch_sz = config.batch_sz
    if config.max_batch_len is not None and batch_sz != 1:
        logger.warning("Need batch size == 1 for splitting in dx chunks. Setting now...")
        batch_sz = 1

    tracks_dataloader_sim = DataLoader(dataset_sim,
                                  batch_size=batch_sz)
    sim_track_fields = dataset_sim.get_track_fields()
    tgt_track_fields = dataset_sim.get_track_fields()

    if not config.read_target:
        tgt_track_fields = dataset_target.get_track_fields()
        tracks_dataloader_target = DataLoader(dataset_target,
                                      batch_size=batch_sz)

        # check if tracks_dataloader_sim and tracks_dataloader_target have the same size
        if len(tracks_dataloader_sim) != len(tracks_dataloader_target):
            raise Exception("target and sim inputs are different in size.")

    # For readout noise: no_noise overrides if explicitly set to True. Otherwise, turn on noise
    # individually for target and guess
    param_list = make_param_list(config)
    logger.info(f"Param list: {param_list}")

    if config.fit_type == "chain":
        param_fit = GradientDescentFitter(relevant_params=param_list,
                                sim_track_fields=sim_track_fields, tgt_track_fields=tgt_track_fields,
                                detector_props=config.detector_props, pixel_layouts=config.pixel_layouts,
                                lr=config.lr, readout_noise_target=(not config.no_noise) and (not config.no_noise_target),
                                readout_noise_guess=(not config.no_noise) and (not config.no_noise_guess),
                                out_label=config.out_label, test_name=config.test_name,
                                max_clip_norm_val=config.max_clip_norm_val, clip_from_range=config.clip_from_range,
                                optimizer_fn=config.optimizer_fn,
                                lr_scheduler=config.lr_scheduler, lr_kw=config.lr_kw,
                                loss_fn=config.loss_fn, loss_fn_kw=config.loss_fn_kw, shift_no_fit=config.shift_no_fit,
                                set_target_vals=config.set_target_vals, set_init_params=config.set_init_params, vary_init=config.vary_init, compute_target_hessian=config.compute_target_hessian,
                                set_params=parse_set_params(config.set_params),
                                config = config, epoch_size=len(tracks_dataloader_sim), keep_in_memory=config.keep_in_memory,
                                diffusion_in_current_sim=config.diffusion_in_current_sim,
                                mc_diff=config.mc_diff,
                                adc_norm=config.chamfer_adc_norm, match_z=config.chamfer_match_z,
                                sim_seed_strategy=config.sim_seed_strategy, target_seed=config.seed, target_fixed_range = config.fixed_range, read_target=config.read_target,
                                probabilistic_sim=config.probabilistic_sim,
                                normalization_scheme=config.normalization_scheme,
                                normalization_scale_sigmoid=config.normalization_scale_sigmoid,
                                normalization_scale_exp_log=config.normalization_scale_exp_log,
                                sz_mini_bt=config.sz_mini_bt, shuffle_bt=config.shuffle_bt, shuffle_seed=config.shuffle_seed, target_noise_seed=config.target_noise_seed,
                                track_offset=config.track_offset, track_offset_lr=config.track_offset_lr,
                                track_offset_prior=config.track_offset_prior, track_offset_prefit_epochs=config.track_offset_prefit_epochs,
                                shift_marginal=config.shift_marginal, shift_marginal_sigma=config.shift_marginal_sigma,
                                resume_from=config.resume_from)
    elif config.fit_type == "scan":
        param_fit = LikelihoodProfiler(relevant_params=param_list,
                                sim_track_fields=sim_track_fields, tgt_track_fields=tgt_track_fields,
                                detector_props=config.detector_props, pixel_layouts=config.pixel_layouts,
                                readout_noise_target=(not config.no_noise) and (not config.no_noise_target),
                                readout_noise_guess=(not config.no_noise) and (not config.no_noise_guess),
                                out_label=config.out_label, test_name=config.test_name,
                                loss_fn=config.loss_fn, loss_fn_kw=config.loss_fn_kw, shift_no_fit=config.shift_no_fit,
                                set_target_vals=config.set_target_vals, set_init_params=config.set_init_params, vary_init=config.vary_init,
                                config = config, keep_in_memory=config.keep_in_memory,
                                diffusion_in_current_sim=config.diffusion_in_current_sim,
                                mc_diff=config.mc_diff,
                                adc_norm=config.chamfer_adc_norm, match_z=config.chamfer_match_z,
                                sim_seed_strategy=config.sim_seed_strategy, target_seed=config.seed, target_fixed_range = config.fixed_range, read_target=config.read_target,
                                scan_tgt_nom=config.scan_tgt_nom, scan_inv_halfwidth=config.scan_inv_halfwidth, scan_init_in_target=config.scan_init_in_target, probabilistic_sim=config.probabilistic_sim,
                                normalization_scheme=config.normalization_scheme,
                                normalization_scale_sigmoid=config.normalization_scale_sigmoid,
                                normalization_scale_exp_log=config.normalization_scale_exp_log)
    elif config.fit_type == "minuit":
        param_fit = MinuitFitter(relevant_params=param_list,
                                sim_track_fields=sim_track_fields, tgt_track_fields=tgt_track_fields,
                                detector_props=config.detector_props, pixel_layouts=config.pixel_layouts,
                                readout_noise_target=(not config.no_noise) and (not config.no_noise_target),
                                readout_noise_guess=(not config.no_noise) and (not config.no_noise_guess),
                                out_label=config.out_label, test_name=config.test_name,
                                loss_fn=config.loss_fn, loss_fn_kw=config.loss_fn_kw, shift_no_fit=config.shift_no_fit,
                                set_target_vals=config.set_target_vals, set_init_params=config.set_init_params, vary_init=config.vary_init,
                                config = config, keep_in_memory=config.keep_in_memory,
                                diffusion_in_current_sim=config.diffusion_in_current_sim,
                                mc_diff=config.mc_diff,
                                adc_norm=config.chamfer_adc_norm, match_z=config.chamfer_match_z,
                                sim_seed_strategy=config.sim_seed_strategy, target_seed=config.seed, target_fixed_range = config.fixed_range, read_target=config.read_target,
                                minimizer_strategy=config.minimizer_strategy, minimizer_tol=config.minimizer_tol, separate_fits=config.separate_fits, probabilistic_sim=config.probabilistic_sim,
                                normalization_scheme=config.normalization_scheme,
                                normalization_scale_sigmoid=config.normalization_scale_sigmoid,
                                normalization_scale_exp_log=config.normalization_scale_exp_log)

    elif config.fit_type == "hess":
        param_fit = HessianCalculator(relevant_params=param_list, set_init_params=config.set_init_params,
                                sim_track_fields=sim_track_fields, tgt_track_fields=tgt_track_fields,
                                detector_props=config.detector_props, pixel_layouts=config.pixel_layouts,
                                readout_noise_target=(not config.no_noise) and (not config.no_noise_target),
                                readout_noise_guess=(not config.no_noise) and (not config.no_noise_guess),
                                out_label=config.out_label, test_name=config.test_name,
                                loss_fn=config.loss_fn, loss_fn_kw=config.loss_fn_kw, shift_no_fit=config.shift_no_fit,
                                set_target_vals=config.set_target_vals, vary_init=config.vary_init,
                                config = config, keep_in_memory=config.keep_in_memory,
                                diffusion_in_current_sim=config.diffusion_in_current_sim,
                                mc_diff=config.mc_diff,
                                adc_norm=config.chamfer_adc_norm, match_z=config.chamfer_match_z,
                                sim_seed_strategy=config.sim_seed_strategy, target_seed=config.seed, target_fixed_range = config.fixed_range, read_target=config.read_target,
                                probabilistic_sim=config.probabilistic_sim,
                                normalization_scheme=config.normalization_scheme,
                                normalization_scale_sigmoid=config.normalization_scale_sigmoid,
                                normalization_scale_exp_log=config.normalization_scale_exp_log,
                                compute_target_hessian=True)

    elif config.fit_type == "chargedrift":
        param_fit = ChargeDriftDiagnostic(relevant_params=param_list, set_init_params=config.set_init_params,
                                inv_lifetime_shifts=config.diag_inv_lifetime_shifts,
                                param_shifts=config.diag_param_shifts,
                                sim_track_fields=sim_track_fields, tgt_track_fields=tgt_track_fields,
                                detector_props=config.detector_props, pixel_layouts=config.pixel_layouts,
                                readout_noise_target=(not config.no_noise) and (not config.no_noise_target),
                                readout_noise_guess=(not config.no_noise) and (not config.no_noise_guess),
                                out_label=config.out_label, test_name=config.test_name,
                                loss_fn=config.loss_fn, loss_fn_kw=config.loss_fn_kw, shift_no_fit=config.shift_no_fit,
                                set_target_vals=config.set_target_vals, vary_init=config.vary_init,
                                set_params=parse_set_params(config.set_params),
                                config = config, keep_in_memory=config.keep_in_memory,
                                diffusion_in_current_sim=config.diffusion_in_current_sim,
                                mc_diff=config.mc_diff,
                                adc_norm=config.chamfer_adc_norm, match_z=config.chamfer_match_z,
                                sim_seed_strategy=config.sim_seed_strategy, target_seed=config.seed, target_fixed_range = config.fixed_range, read_target=config.read_target,
                                probabilistic_sim=config.probabilistic_sim,
                                normalization_scheme=config.normalization_scheme,
                                normalization_scale_sigmoid=config.normalization_scale_sigmoid,
                                normalization_scale_exp_log=config.normalization_scale_exp_log)

    else:
        raise Exception(f"Unknown fit type: {config.fit_type}. Supported types are 'chain', 'scan', 'minuit', 'hess' and 'chargedrift'.")

    # with cProfile.Profile() as pr:

    trace_started = False
    if config.profile:
        profile_dir = "./profiling/"
        logger.info(f"Profiling execution. Output in {profile_dir}")
        profile_options_cls = getattr(jax.profiler, "ProfileOptions", None)
        try:
            if profile_options_cls is not None:
                options = profile_options_cls()
                options.host_tracer_level = 2
                jax.profiler.start_trace(profile_dir, profiler_options=options)
            else:
                logger.warning("jax.profiler.ProfileOptions not available; using default start_trace settings")
                jax.profiler.start_trace(profile_dir)
            trace_started = True
        except TypeError:
            # Older/newer JAX variants may accept different start_trace kwargs.
            logger.warning("Falling back to jax.profiler.start_trace(profile_dir) for this JAX version")
            jax.profiler.start_trace(profile_dir)
            trace_started = True
        jax.profiler.save_device_memory_profile("memory.prof")

    if config.read_target:
        param_fit.fit(tracks_dataloader_sim, config.input_file_tgt, epochs=config.epochs, iterations=iterations, save_freq=config.save_freq)
    else:
        param_fit.fit(tracks_dataloader_sim, tracks_dataloader_target, epochs=config.epochs, iterations=iterations, save_freq=config.save_freq)

    
    if config.profile and trace_started:
        logger.info("Ending profiling")
        jax.profiler.stop_trace()

    # pr.dump_stats('prof.prof')
    # jax.profiler.stop_trace()
    return 0, 'Fitting successful'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", dest="param_list", default=[], nargs="+", required=True,
                        help="List of parameters to optimize. See consts_ep.py")
    parser.add_argument("--input_file_sim", dest="input_file_sim",
                        default="/sdf/group/neutrino/cyifan/muon-sim/fake_data_S1/edepsim-output.h5",
                        help="Input sim data file")
    parser.add_argument("--input_file_tgt", dest="input_file_tgt",
                        default="/sdf/group/neutrino/cyifan/muon-sim/fake_data_S1/edepsim-output.h5",
                        help="Input target data file")
    parser.add_argument("--detector_props", dest="detector_props",
                        default="src/larndsim/detector_properties/module0.yaml",
                        help="Path to detector properties YAML file")
    parser.add_argument("--pixel_layouts", dest="pixel_layouts",
                        default="src/larndsim/pixel_layouts/multi_tile_layout-2.4.16_v4.yaml",
                        help="Path to pixel layouts YAML file")
    parser.add_argument("--lr", dest="lr", default=1, type=float,
                        help="Learning rate -- used for all params")
    parser.add_argument("--batch_sz", dest="batch_sz", default=1, type=int,
                        help="Batch size for fitting (tracks).")
    parser.add_argument("--epochs", dest="epochs", default=100, type=int,
                        help="Number of epochs")
    parser.add_argument("--seed", dest="seed", default=2, type=int,
                        help="Random seed for target construction")
    parser.add_argument("--data_seed", dest="data_seed", default=3, type=int,
                        help="Random seed for data picking if not using the whole set")
    parser.add_argument("--shuffle_seed", dest="shuffle_seed", default=42, type=int,
                        help="Random seed for shuffling the batch order within an epoch")
    parser.add_argument("--target_noise_seed", dest="target_noise_seed", default=0, type=int,
                        help="Noise realization of the simulated target (0: the default one used so far)")
    parser.add_argument("--track_offset", dest="track_offset", default=False, action="store_true",
                        help="Fit a per-track 2-D offset of the sim track in the pixel plane (nuisance, fix 1)")
    parser.add_argument("--track_offset_lr", dest="track_offset_lr", default=0.01, type=float,
                        help="Per-track Adam step size for the offsets [cm], scaled by the main LR schedule shape")
    parser.add_argument("--track_offset_prior", dest="track_offset_prior", default=0.05, type=float,
                        help="Gaussian prior width of each offset component [cm], on the NLL scale")
    parser.add_argument("--shift_marginal", dest="shift_marginal", default=None, choices=["perp3", "2d4", "2d5"],
                        help="Fix 2: marginalise the marginal LLHD over fixed sideways (pixel-plane) shifts of every "
                             "track (quadrature rule; no position is fitted). Costs one simulation per copy.")
    parser.add_argument("--shift_marginal_sigma", dest="shift_marginal_sigma", default=0.04, type=float,
                        help="Width [cm] of the Gaussian position error per component for --shift_marginal.")
    parser.add_argument("--track_offset_prefit_epochs", dest="track_offset_prefit_epochs", default=0, type=int,
                        help="Offset-only passes over all batches at the initial parameters before the fit")
    parser.add_argument("--vary-init", dest="vary_init", default=False, action="store_true",
                        help="Randomly sample initial guess (vs starting at nominal value)")
    parser.add_argument("--data_sz", dest="data_sz", default=None, type=int,
                        help="Data size for fitting (number of tracks); input negative values to run on the whole dataset")
    parser.add_argument("--no-noise", dest="no_noise", default=False, action="store_true",
                        help="Flag to turn off readout noise (both target and guess)")
    parser.add_argument("--no-noise-target", dest="no_noise_target", default=False, action="store_true",
                        help="Flag to turn off readout noise (just target, guess has noise)")
    parser.add_argument("--no-noise-guess", dest="no_noise_guess", default=False, action="store_true",
                        help="Flag to turn off readout noise (just guess, target has noise)")
    parser.add_argument("--save_freq", dest="save_freq", default=10, type=int,
                        help="Save frequency of the result")
    parser.add_argument("--random_nevents", dest="random_nevents", default=False, action="store_true",
                        help="Flag of whether sampling the events randomly or sequentially")
    parser.add_argument("--track_len_sel", dest="track_len_sel", default=2., type=float,
                        help="Track selection requirement on track length.")
    parser.add_argument("--max_abs_costheta_sel", dest="max_abs_costheta_sel", default=0.966, type=float,
                        help="Theta is the angle of track wrt to the z axis. Remove tracks which are very colinear with z.")
    parser.add_argument("--min_abs_segz_sel", dest="min_abs_segz_sel", default=15., type=float,
                        help="Remove track segments that are close to the cathode.")
    parser.add_argument("--track_z_bound", dest="track_z_bound", default=28., type=float,
                        help="Set z bound to keep healthy set of tracks")
    parser.add_argument("--out_label", dest="out_label", default="",
                        help="Label for output pkl file")
    parser.add_argument("--test_name", dest="test_name", default="",
                        help="Name of the test")
    parser.add_argument("--fixed_range", dest="fixed_range", default=None, type=float,
                        help="Construct target by sampling in a certain range (fraction of nominal)")
    parser.add_argument("--max_clip_norm_val", dest="max_clip_norm_val", default=None, type=float,
                        help="If passed, does gradient clipping (norm)")
    parser.add_argument("--clip_from_range", dest="clip_from_range", default=False, action="store_true",
                        help="Flag to clip the fitted parameters at the nominal ranges")
    parser.add_argument("--optimizer_fn", dest="optimizer_fn", default="Adam",
                        help="Choose optimizer function (here Adam vs SGD")
    parser.add_argument("--lr_scheduler", dest="lr_scheduler", default=None,
                        help="Schedule learning rate, e.g. ExponentialLR")
    parser.add_argument("--lr_kw", dest="lr_kw", default=None, type=json.loads,
                        help="kwargs for learning rate scheduler, as string dict")
    parser.add_argument("--iterations", dest="iterations", default=None, type=int,
                        help="Number of iterations to run. Overrides epochs.")
    parser.add_argument("--loss_fn", dest="loss_fn", default=None,
                        help="Loss function to use. Named options are SDTW and space_match.")
    parser.add_argument("--loss_fn_kw", dest="loss_fn_kw", default=None, type=json.loads,
                        help="Loss function keyword arguments.")
    parser.add_argument("--max_batch_len", dest="max_batch_len", default=None, type=float,
                        help="Max dx [cm] per batch. If passed, will add tracks to batch until overflow, splitting where needed")
    parser.add_argument("--max_nbatch", dest="max_nbatch", default=None, type=int,
                        help="Upper number of different batches taken from the data, given the max_batch_len. Overrides data_sz.")
    parser.add_argument("--print_input", dest="print_input", default=False, action="store_true",
                        help="print the event and track id per batch.")
    parser.add_argument("--shift_no_fit", dest="shift_no_fit", default=[], nargs="+",
                        help="Set of params to shift in target sim without fitting them (robustness/separability check).")
    parser.add_argument("--set_target_vals", dest="set_target_vals", default=[], nargs="+",
                        help="Explicitly set values of target. Syntax is <param1> <val1> <param2> <val2>...")
    parser.add_argument("--set_params", dest="set_params", default=[], nargs="+",
                        help="Fix non-fitted parameters in BOTH sim and target (global override of the reference values). Syntax is <param1> <val1> <param2> <val2>...")
    parser.add_argument("--set_init_params", dest="set_init_params", default=[], nargs="+",
                        help="Init parameter values. Syntax is <param1> <val1> <param2> <val2>...")
    parser.add_argument("--scan_inv_halfwidth", dest="scan_inv_halfwidth", default=None, type=float,
                        help="Scan on a grid uniform in 1/x centred on the target value: 1/x_tgt +- this half-width.")
    parser.add_argument("--scan_init_in_target", dest="scan_init_in_target", default=False, action="store_true",
                        help="Also apply --set_init_params values of non-scanned params to the target (fixed at truth).")
    parser.add_argument("--scan_tgt_nom", dest="scan_tgt_nom", default=False, action="store_true",
                        help="Set the gradient and loss scan target to the parameter nominal value, otherwise there will be a target throw.")
    parser.add_argument('--mode', type=str, help='Mode used to simulate the induced current on the pixels', choices=['lut', 'parametrized'], default='lut')
    parser.add_argument('--electron_sampling_resolution', type=float, required=True, help='Electron sampling resolution')
    parser.add_argument('--number_pix_neighbors', type=int, required=True, help='Number of pixel neighbors')
    parser.add_argument('--signal_length', type=int, required=True, help='Signal length')
    parser.add_argument('--lut_file', type=str, required=False, default="src/larndsim/detector_properties/response_44_v2a_full_tick.npz", help='Path to the LUT file')
    parser.add_argument('--keep_in_memory', default=False, action="store_true", help='Keep the expected output of each batch in memory')
    parser.add_argument('--compute_target_hessian', default=False, action="store_true", help='Computes the Hessian at the target for every batch')
    parser.add_argument('--non_deterministic', default=False, action="store_true", help='Make the computation slightly non-deterministic for faster computation')
    parser.add_argument('--debug_nans', default=False, action="store_true", help='Debug NaNs (much slower)')
    parser.add_argument('--cpu_only', default=False, action="store_true", help='Run on CPU only')
    parser.add_argument('--fit_type', type=str, choices=['chain', 'scan', 'minuit', 'hess', 'chargedrift'], required=True)
    parser.add_argument('--diag_inv_lifetime_shifts', type=lambda v: [float(x) for x in v.split(',')], default=[0.0],
                        help='chargedrift: comma-separated 1/lifetime shifts (1/us) at which to evaluate the sim, '
                             'e.g. "0,-1.9e-5,4.0e-5" (0 = truth)')
    parser.add_argument('--diag_param_shifts', type=lambda v: [(x.split(':')[0], float(x.split(':')[1])) for x in v.split(',') if x],
                        default=[], help='chargedrift: comma-separated relative parameter shifts name:rel, e.g. '
                                         '"Ab:0.01,Ab:-0.01,kb:0.02,kb:-0.02" (sims with that parameter x (1 + rel))')
    parser.add_argument('--minimizer_strategy', type=int, choices=[0, 1, 2], default=1, help='Minimizer strategy for Minuit')
    parser.add_argument('--minimizer_tol', type=float, default=1e-4, help='Minimizer tolerance for Minuit')
    parser.add_argument('--separate_fits', default=False, action="store_true", help='Separate fits for each batch')
    parser.add_argument('--diffusion_in_current_sim', action='store_true', help='Use diffusion in current simulation')
    parser.add_argument('--sim_seed_strategy', default="different", type=str, choices=['same', 'different', 'different_epoch', 'random', 'constant'],
                        help='Strategy to choose the seed for the simulation (the seed for target is the batch id). It can be "same" (same for target and sim), "different" (different for target and sim but constant across epochs), "different_epoch" (different for target and sim, and in the simulation the key is different per epoch)"random" (different between target and sim and random across epochs), "constant" (the seed is constant across batches).')
    parser.add_argument('--chamfer_adc_norm', default=1., type=float, help='ADC normalisation wrt to position (cm)')
    parser.add_argument('--chamfer_match_z', default=False, action="store_true", help='match z (converted using the iterated simulation v_drift value for both the target and simulation) instead of t')
    parser.add_argument('--mc_diff', default=False, action="store_true", help='Use MC diffusion')
    parser.add_argument('--live_selection', default=False, action="store_true", help='Whether to run live selection or not')
    parser.add_argument('--read_target', default=False, action="store_true", help='read data(-like) target')
    parser.add_argument('--probabilistic_sim', '--probabilistic-sim', default=False, action="store_true", help='Use probabilistic sim')
    parser.add_argument('--link_diffusion', default=False, action='store_true',
                        help='Link long_diff and tran_diff using mobility/field transport relation (default: off).')
    parser.add_argument('--shuffle_bt', default=False, action="store_true", help='shuffle the batch order within an epoch')
    parser.add_argument('--sz_mini_bt', type=int, default=1, help='Number of mini-batch for one update')
    parser.add_argument('--normalization_scheme', type=str, default='sigmoid', choices=['sigmoid', 'exp_log', 'divide'],
                        help='Parameter normalization scheme used during fitting')
    parser.add_argument('--normalization_scale_sigmoid', type=float, default=1.0,
                        help='Sigmoid normalization slope scale (<1 makes mapping flatter)')
    parser.add_argument('--normalization_scale_exp_log', type=float, default=1.0,
                        help='exp_log normalization slope scale (<1 makes mapping flatter in norm space)')
    parser.add_argument('--use_dedx_density', dest='use_dedx_density', action='store_true', default=False,
                        help='Use dE/dx density propagation in quenching.')
    parser.add_argument('--dedx_density_mode', type=str, default='histogram',
                        choices=['histogram', 'flow'],
                        help='dE/dx density model. histogram (default) or flow (trained CNF).')
    parser.add_argument('--flow_expectation_mode', type=str, default='sample',
                        choices=['grid', 'quadrature', 'sample'],
                        help='Flow-mode expectation method. sample=Monte Carlo draws from p(dEdx|R) (default), quadrature=deterministic Gauss-Legendre, grid=legacy bin-center integration.')
    parser.add_argument('--flow_quadrature_nodes', type=int, default=16,
                        choices=[8, 12, 16, 24, 32],
                        help='Number of Gauss-Legendre nodes for flow quadrature mode.')
    parser.add_argument('--flow_quadrature_y_clip', type=float, default=5.0,
                        help='Half-range in normalized flow latent y integrated by quadrature ([-clip, clip]).')
    parser.add_argument('--profile', default=False, action='store_true', help='Should run some xprof execution profiling')
    parser.add_argument('--no_chop', default=False, action='store_true', help='Disable chopping in data loading')
    parser.add_argument('--no_pad', default=False, action='store_true', help='Disable padding in data loading')
    parser.add_argument("--resume_from", dest="resume_from", default=None, type=str, help="Resume chain fit from a saved history_iter*.pkl checkpoint")

    try:
        args = parser.parse_args()
        retval, status_message = main(args)
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        if "DNN library initialization failed" in tb:
            status_message = (
                "Error: Fitting failed due to GPU DNN/CuDNN initialization. "
                "Use --cpu_only or upgrade runtime CuDNN to match JAX build requirements."
            )
        else:
            status_message = 'Error: Fitting failed.'
        retval = 1

    logger.info(status_message)
    exit(retval)
