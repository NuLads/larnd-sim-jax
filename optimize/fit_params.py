import os, sys

larndsim_dir=os.path.abspath(os.path.join(os.path.dirname( __file__ ), '..'))
src_dir = os.path.join(larndsim_dir, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
if larndsim_dir not in sys.path:
    sys.path.insert(0, larndsim_dir)
import shutil
import pickle
import numpy as np
from .ranges import ranges
from larndsim.sim_jax import get_size_history
from larndsim.losses_jax import mse_adc, mse_time, mse_time_adc, chamfer_3d, sdtw_adc, sdtw_time, sdtw_time_adc, adc2charge, nll_loss, llhd_loss #, sinkhorn_loss
from larndsim.consts_jax import build_params_class, load_detector_properties, load_lut, apply_diffusion_link
from larndsim.detsim_jax import validate_event_ids_for_packing, validate_local_event_ids
from larndsim.softdtw_jax import SoftDTW
from jax.flatten_util import ravel_pytree
import logging
import optax
import jax
import jax.numpy as jnp
from time import time
from jax import value_and_grad, grad
import iminuit

from tqdm import tqdm

from .strategies import LUTSimulation, LUTProbabilisticSimulation, ParametrizedSimulation, GenericLossStrategy

from ctypes import cdll
# libcudart = cdll.LoadLibrary('libcudart.so')

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

def value_and_grad_fwd(f, argnums=0, has_aux=False):
    """
    Computes the primal value and the gradient using forward-mode autodiff,
    with full support for auxiliary data.
    """
    def wrapper(*args, **kwargs):
        out = f(*args, **kwargs)
        if has_aux:
            y, aux = out
            # Return 'y' for jacfwd to differentiate, and (y, aux) to pass through
            return y, (y, aux)
        else:
            y = out
            # Return 'y' for jacfwd, and a copy of 'y' to pass through
            return y, y

    # We use jacfwd with has_aux=True so it captures our injected auxiliary data
    fwd_fn = jax.jacfwd(wrapper, argnums=argnums, has_aux=True)

    def val_and_grad_fn(*args, **kwargs):
        grad, aux_out = fwd_fn(*args, **kwargs)
        if has_aux:
            y, aux = aux_out
            return (y, aux), grad
        else:
            y = aux_out
            return y, grad
            
    return val_and_grad_fn

def serialize_value(v):
    if hasattr(v, 'shape'):
        # Check if it's a scalar (0-dimensional) or multi-dimensional
        if len(v.shape) == 0 or (len(v.shape) == 1 and v.shape[0] == 1):
            # Scalar JAX array -> Python float
            return float(v)
        else:
            # Multi-dimensional JAX array -> numpy array
            return np.array(v)
    elif hasattr(v, 'item'):
        # Fallback for other array-like objects with item()
        return float(v)
    else:
        # Already Python type
        return v

def serialize_param_state(params, relevant):
    """Serialize selected fields from params container into plain Python values."""
    return {par: serialize_value(getattr(params, par)) for par in relevant}

def restore_param_state(ref_params, state_dict):
    """Restore params container from serialized field dictionary."""
    return ref_params.replace(**{key: float(val) for key, val in state_dict.items()})


def normalize_param(param_val, param_name, scheme="divide", undo_norm=False):
    if scheme == "divide":
        if undo_norm:
            out_val = param_val * ranges[param_name]['nom']
        else:
            out_val = param_val / ranges[param_name]['nom']

        return out_val
    elif scheme == "standard":
        sigma = (ranges[param_name]['up'] - ranges[param_name]['down']) / 2.

        if undo_norm:
            out_val = param_val*sigma**2 + ranges[param_name]['nom']
        else:
            out_val = (param_val - ranges[param_name]['nom']) / sigma**2
            
        return out_val
    elif scheme == "none":
        return param_val
    else:
        raise ValueError(f"No normalization method called {scheme}")
    
def extract_relevant_params(params, relevant):
    return {par: getattr(params, par) for par in relevant}

def format_hessian(hess):
    flatten_hessian, _ = ravel_pytree(hess)
    return flatten_hessian.tolist()

def remove_noise_from_params(params):
    noise_params = ('RESET_NOISE_CHARGE', 'UNCORRELATED_NOISE_CHARGE')
    return params.replace(**{key: 0. for key in noise_params})


# log/exp mapping for positive-only parameters, with nominal value at exp(0) and no hard upper bound (can be extended to softplus if needed); affine mapping for real-valued parameters (shift_x/y/z), with nominal value at 0 and sigma = (up - down) / 2 from ranges.py
# def map_norm_to_phys(val, key):
#     """Map unconstrained norm value to physical space.

#     For positive-only parameters:
#         phys = nom * exp(val)
#         - val=0  → phys=nom  (starts at nominal)
#         - Jacobian = nom * exp(val) = phys  (uniform in log space, never zero)
#         - No upper hard bound, but physically motivated params rarely need it.
#           If hard upper bound is required, use softplus variant below.

#     For real-valued parameters (shift_x/y/z):
#         phys = nom + sigma * val
#         - val=0  → phys=nom
#         - Jacobian = sigma  (constant, no compression anywhere)
#         - sigma = (up - down) / 2 from ranges.py
#     """
#     ptype = param_type.get(key, 'positive')

#     if ptype == 'positive':
#         nom = ranges[key]['nom']
#         return nom * jnp.exp(val)

#     else:  # 'real'
#         nom = ranges[key]['nom']
#         sigma = (ranges[key]['up'] - ranges[key]['down']) / 2.0
#         return nom + sigma * val


# def map_phys_to_norm(val, key):
#     """Inverse of map_norm_to_phys — initialise norm from a known physical value."""
#     ptype = param_type.get(key, 'positive')

#     if ptype == 'positive':
#         nom = ranges[key]['nom']
#         # Guard against log(0) if val is at the min boundary
#         val = jnp.maximum(val, jnp.finfo(jnp.float32).tiny)
#         return jnp.log(val / nom)

#     else:  # 'real'
#         nom = ranges[key]['nom']
#         sigma = (ranges[key]['up'] - ranges[key]['down']) / 2.0
#         return (val - nom) / sigma

# Optional inverse parameterization for the sigmoid scheme.
# LARND_FIT_INVERSE_PARAMS="lifetime" (comma-separated) makes the sigmoid act
# on 1/x instead of x for those keys:
#     1/x = inv_low + (inv_high - inv_low) * sigmoid(scale * val)
# with inv_high = 1/min and inv_low = 1/(INVERSE_MAX_FACTOR * max). The upper
# physical bound is pushed out by INVERSE_MAX_FACTOR so that large-x targets
# (e.g. τ near 3000 µs) are not squeezed against the sigmoid edge.
# Unset (default) = the original linear-in-x sigmoid.
INVERSE_MAX_FACTOR = 10.0
INVERSE_PARAMS = frozenset(
    p.strip() for p in os.environ.get("LARND_FIT_INVERSE_PARAMS", "").split(",") if p.strip()
)


def _inverse_bounds(key):
    return 1.0 / (INVERSE_MAX_FACTOR * ranges[key]['max']), 1.0 / ranges[key]['min']


# Parameter normalization mappings.
def map_norm_to_phys(val, key, scheme="sigmoid", scale=1.0):
    if scheme == "sigmoid" and key in INVERSE_PARAMS:
        inv_low, inv_high = _inverse_bounds(key)
        return 1.0 / (inv_low + (inv_high - inv_low) * jax.nn.sigmoid(scale * val))

    if scheme == "sigmoid":
        low, high = ranges[key]['min'], ranges[key]['max']
        return low + (high - low) * jax.nn.sigmoid(scale * val)

    if scheme == "exp_log":
        nom = ranges[key]['nom']
        if nom <= 0:
            raise ValueError(f"exp_log normalization requires positive nominal value for '{key}', got {nom}")
        return nom * jnp.exp(scale * val)

    raise ValueError(f"Unsupported normalization scheme in map_norm_to_phys: {scheme}")


def map_phys_to_norm(val, key, scheme="sigmoid", scale=1.0):
    if scale <= 0:
        raise ValueError(f"Normalization scale must be > 0 for scheme '{scheme}', got {scale}")

    if scheme == "sigmoid" and key in INVERSE_PARAMS:
        inv_low, inv_high = _inverse_bounds(key)
        eps = jnp.finfo(jnp.float32).eps
        frac = jnp.clip((1.0 / val - inv_low) / (inv_high - inv_low), eps, 1.0 - eps)
        return jnp.log(frac / (1.0 - frac)) / scale

    if scheme == "sigmoid":
        low, high = ranges[key]['min'], ranges[key]['max']
        eps = jnp.finfo(jnp.float32).eps
        frac = jnp.clip((val - low) / (high - low), eps, 1.0 - eps)
        return jnp.log(frac / (1.0 - frac)) / scale

    if scheme == "exp_log":
        nom = ranges[key]['nom']
        if nom <= 0:
            raise ValueError(f"exp_log normalization requires positive nominal value for '{key}', got {nom}")
        eps = jnp.finfo(jnp.float32).tiny
        return jnp.log(jnp.maximum(val, eps) / nom) / scale

    raise ValueError(f"Unsupported normalization scheme in map_phys_to_norm: {scheme}")

class ParamFitter:
    def __init__(self, relevant_params, set_init_params, sim_track_fields, tgt_track_fields,
                 detector_props, pixel_layouts,
                 loss_fn=None, loss_fn_kw=None, readout_noise_target=True, readout_noise_guess=False, 
                 out_label="", test_name="this_test",
                 shift_no_fit=[], set_target_vals=[], set_params={}, vary_init=False, keep_in_memory=False,
                 compute_target_hessian=False, sim_seed_strategy="different",
                 target_seed=0, target_fixed_range=None,
                 adc_norm=1, match_z=True,
                 diffusion_in_current_sim=False,
                 mc_diff = False,
                 read_target=False,
                 probabilistic_sim=False,
                 normalization_scheme="sigmoid",
                 normalization_scale_sigmoid=1.0,
                 normalization_scale_exp_log=1.0,
                 sz_mini_bt=1, shuffle_bt=False, shuffle_seed=42, resume_from=None,
                 target_noise_seed=0,
                 track_offset=False, track_offset_lr=0.01, track_offset_prior=0.05,
                 track_offset_prefit_epochs=0, shift_marginal=None, shift_marginal_sigma=0.04,
                 config = {}):

        self.read_target = read_target
        self.shift_no_fit = shift_no_fit
        self.set_params = set_params
        self.detector_props = detector_props
        self.pixel_layouts = pixel_layouts
        self.resume_from = resume_from
        self.resumed = False
        self.total_iter = 0
        self.readout_noise_target = readout_noise_target
        self.readout_noise_guess = readout_noise_guess
        self.vary_init = vary_init
        self.normalization_scheme = normalization_scheme
        self.normalization_scale_sigmoid = float(normalization_scale_sigmoid)
        self.normalization_scale_exp_log = float(normalization_scale_exp_log)
        self.target_seed = target_seed
        # Offsets the random key of the simulated target (batch i uses i + 1 + 10^6 * seed).
        # 0 keeps the target of earlier fits; a non-zero seed gives a new noise realization
        # with the same target parameters, cached under its own file name.
        self.target_noise_seed = int(target_noise_seed)
        # Per-track sideways offset nuisance (fix 1): a 2-D shift of every segment of a track in the
        # pixel plane (sim x, y; sim z is the drift axis after swap_xz), fitted per track with its own
        # Adam state from the gradient of the same loss. Gaussian prior of width track_offset_prior [cm]
        # per component, on the NLL scale (loss x n_tgt_hits). Only the simulation is shifted.
        self.track_offset = bool(track_offset)
        self.track_offset_lr = float(track_offset_lr)
        self.track_offset_prior = float(track_offset_prior)
        self.track_offset_prefit_epochs = int(track_offset_prefit_epochs)
        self._toff_index = None
        # Sideways-shift marginalisation (fix 2): no per-track position is fitted. Each batch is
        # simulated K times with every track moved by a fixed pixel-plane shift sigma * u_k, in the
        # track's own frame (u = (perpendicular, along) the track's pixel-plane projection), and the
        # marginal LLHD uses the weighted mixture of the K predictions (Gauss-Hermite type weights
        # for a Gaussian position error of width shift_marginal_sigma [cm] per component).
        #   perp3: u_perp in {0, +sqrt3, -sqrt3}, w {2/3, 1/6, 1/6}       (1-D, exact to degree 5)
        #   2d4:   u in {(+-sqrt2, 0), (0, +-sqrt2)}, w 1/4 each            (2-D, exact to degree 3)
        #   2d5:   (0, 0) w 1/2; (+-2, 0), (0, +-2) w 1/8 each              (2-D, exact to degree 3)
        rules = {
            'perp3': ([(0.0, 0.0), (3 ** 0.5, 0.0), (-3 ** 0.5, 0.0)], [2 / 3, 1 / 6, 1 / 6]),
            '2d4': ([(2 ** 0.5, 0.0), (-2 ** 0.5, 0.0), (0.0, 2 ** 0.5), (0.0, -2 ** 0.5)], [0.25] * 4),
            '2d5': ([(0.0, 0.0), (2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)], [0.5] + [0.125] * 4),
        }
        self.shift_marginal = shift_marginal if shift_marginal not in (None, '', 'none', 'off') else None
        self.shift_marginal_sigma = float(shift_marginal_sigma)
        if self.shift_marginal is not None:
            if self.shift_marginal not in rules:
                raise ValueError(f"shift_marginal must be one of {sorted(rules)}")
            if self.track_offset:
                raise ValueError("shift_marginal and track_offset cannot be combined")
            pts, w = rules[self.shift_marginal]
            self._smix_pts = np.asarray(pts, dtype=np.float32) * self.shift_marginal_sigma
            self._smix_logw = np.log(np.asarray(w, dtype=np.float32))
            logger.info(f"shift_marginal {self.shift_marginal}: sigma {self.shift_marginal_sigma} cm, "
                        f"{len(w)} copies, shifts (perp, along) [cm] {self._smix_pts.tolist()}, weights {w}")
        self.target_fixed_range = target_fixed_range
        self.diffusion_in_current_sim = diffusion_in_current_sim
        self.mc_diff = mc_diff
        self.link_diffusion = bool(getattr(config, "link_diffusion", False))
        self._diffusion_anchor = "long_diff"

        self.out_label = out_label
        self.test_name = test_name

        self.compute_target_hessian = compute_target_hessian

        self.current_mode = config.mode
        self.electron_sampling_resolution = config.electron_sampling_resolution
        self.number_pix_neighbors = config.number_pix_neighbors
        self.signal_length = config.signal_length
        self.use_dedx_density = bool(getattr(config, "use_dedx_density", False))
        self.dedx_density_mode = getattr(config, "dedx_density_mode", "histogram")
        self.flow_expectation_mode = getattr(config, "flow_expectation_mode", "sample")
        self.flow_quadrature_nodes = int(getattr(config, "flow_quadrature_nodes", 16))
        self.flow_quadrature_y_clip = float(getattr(config, "flow_quadrature_y_clip", 5.0))
        self.probabilistic_sim = probabilistic_sim
        self.sz_mini_bt = sz_mini_bt
        self.shuffle_bt = shuffle_bt
        self.shuffle_seed = shuffle_seed
        self.sim_track_fields = sim_track_fields
        self.tgt_track_fields = tgt_track_fields

        print(
            "Using dE/dx density propagation: "
            f"{self.use_dedx_density}, mode: {self.dedx_density_mode}, "
            f"flow_expectation_mode: {self.flow_expectation_mode}, "
            f"flow_quadrature_nodes: {self.flow_quadrature_nodes}, "
            f"flow_quadrature_y_clip: {self.flow_quadrature_y_clip}"
        )

        if self.normalization_scheme not in ("sigmoid", "exp_log", "divide"):
            raise ValueError(
                f"Unknown normalization_scheme '{self.normalization_scheme}'. "
                "Use one of: sigmoid, exp_log, divide"
            )
        if INVERSE_PARAMS:
            if self.normalization_scheme != "sigmoid":
                raise ValueError(f"LARND_FIT_INVERSE_PARAMS={sorted(INVERSE_PARAMS)} requires normalization_scheme=sigmoid")
            for _k in sorted(INVERSE_PARAMS):
                _lo, _hi = _inverse_bounds(_k)
                logger.info(f"Inverse sigmoid parameterization for {_k}: 1/{_k} in [{_lo:.4g}, {_hi:.4g}]")

        if self.normalization_scale_sigmoid <= 0:
            raise ValueError(f"normalization_scale_sigmoid must be > 0, got {self.normalization_scale_sigmoid}")
        if self.normalization_scale_exp_log <= 0:
            raise ValueError(f"normalization_scale_exp_log must be > 0, got {self.normalization_scale_exp_log}")
        if 'eventID' in self.sim_track_fields:
            self.evt_id = 'eventID'
        else:
            self.evt_id = 'event_id'

        if type(relevant_params) == dict:
            self.relevant_params_list = list(relevant_params.keys())
            self.relevant_params_dict = relevant_params
        elif type(relevant_params) == list:
            self.relevant_params_list = relevant_params
            self.relevant_params_dict = None
        else:
            raise TypeError("relevant_params must be list of param names or list of dicts with learning rates")

        if self.link_diffusion and {"long_diff", "tran_diff"}.issubset(set(self.relevant_params_list)):
            raise ValueError(
                "--link_diffusion is enabled, so long_diff and tran_diff are not independent. "
                "Fit only one of them."
            )
        if self.link_diffusion:
            has_long = "long_diff" in self.relevant_params_list
            has_tran = "tran_diff" in self.relevant_params_list
            if has_long ^ has_tran:
                self._diffusion_anchor = "long_diff" if has_long else "tran_diff"
                logger.info(
                    "Auto-selected diffusion-link anchor from fit params: %s",
                    self._diffusion_anchor,
                )
            # The other diffusion field is derived via apply_diffusion_link.
            # Track it separately so we can log its trajectory in the pkl.
            self._linked_derived = "tran_diff" if self._diffusion_anchor == "long_diff" else "long_diff"
        else:
            self._linked_derived = None

        self.target_val_dict = None
        if len(set_target_vals) > 0:
            if len(set_target_vals) % 2 != 0:
                raise ValueError("Incorrect format for set_target_vals!")
            
            self.target_val_dict = {}
            for i_val in range(len(set_target_vals)//2):
                param_name = set_target_vals[2*i_val]
                param_val = set_target_vals[2*i_val+1]
                self.target_val_dict[param_name] = float(param_val)

        self.set_init_params = set_init_params

        if self.current_mode == 'lut':
            self.lut_file = config.lut_file
        else:
            self.lut_file = None

        self.setup_params()

        if not self.read_target:
            self.make_target_sim()

        loss_functions = {
            "mse_adc": (mse_adc, {}),
            "mse_time": (mse_time, {}),
            "mse_time_adc": (mse_time_adc, {'alpha': 0.5}),
            "chamfer_3d": (chamfer_3d, {'adc_norm': adc_norm, 'match_z': match_z}),
            "sdtw_adc": (sdtw_adc, {'gamma': 1.}),
            "sdtw_time": (sdtw_time, {'gamma': 1.}),
            "sdtw_time_adc": (sdtw_time_adc, {'gamma': 1., 'alpha': 0.5}),
            "nll": (nll_loss, {'adc_norm': adc_norm, 'sigma': 1.0}),
            "llhd": (llhd_loss, {}),
            "dqdt_radial": (None, {}),
            #"sinkhorn_loss": (sinkhorn_loss, {})
        }

        # Set up loss function -- can pass in directly, or choose a named one
        if loss_fn is None or loss_fn == "space_match":
            loss_fn = "mse_adc"
        elif loss_fn == "SDTW":
            loss_fn = "sdtw_adc"
    
        if isinstance(loss_fn, str):
            if loss_fn not in loss_functions:
                raise ValueError(f"Loss function {loss_fn} not supported")
            self.loss_fn, self.loss_fn_kw = loss_functions[loss_fn]
            if loss_fn_kw is not None:
                self.loss_fn_kw.update(loss_fn_kw) #Adding the user defined kwargs
            logger.info(f"Using loss function {loss_fn} with kwargs {self.loss_fn_kw}")

        else:
            self.loss_fn = loss_fn
            self.loss_fn_kw = {}
            logger.info("Using custom loss function")

        if loss_fn in ['sdtw_adc', 'sdtw_time', 'sdtw_time_adc']: #Need to setup the sdtw class for the loss function
            self.loss_fn_kw['dstw'] = SoftDTW(**self.loss_fn_kw)
        
        # Set up loss strategy based on loss function and simulation type
        if loss_fn == 'llhd':
            from .strategies import ProbabilisticLossStrategy
            self.loss_strategy = ProbabilisticLossStrategy(loss_fn=llhd_loss, **self.loss_fn_kw)
        elif loss_fn == 'dqdt_radial':
            from .strategies import DQDtRadialLossStrategy
            self.loss_strategy = DQDtRadialLossStrategy(**self.loss_fn_kw)
            logger.info(f"Using DQDtRadialLossStrategy with kwargs {self.loss_fn_kw}")
        elif self.probabilistic_sim:
            # Use CollapsedProbabilisticLossStrategy for probabilistic simulation with deterministic losses
            from .strategies import CollapsedProbabilisticLossStrategy
            self.loss_strategy = CollapsedProbabilisticLossStrategy(loss_fn=self.loss_fn, **self.loss_fn_kw)
            logger.info(f"Using CollapsedProbabilisticLossStrategy with {loss_fn}")
        else:
            self.loss_strategy = GenericLossStrategy(self.loss_fn, **self.loss_fn_kw)

        self.training_history = {}
        for param in self.relevant_params_list:
            self.training_history[param] = []
            self.training_history[param + '_target'] = []
            self.training_history[param + '_init'] = [getattr(self.current_params, param)]

        for param in self.shift_no_fit:
            self.training_history[param + '_target'] = []

        # Log the linked-diffusion derived parameter's trajectory too.
        # It has no direct gradient (not in relevant_params_list) but its
        # value evolves each iteration as anchor and eField change.
        if self._linked_derived is not None:
            d = self._linked_derived
            self.training_history[d] = []
            self.training_history[d + '_target'] = []
            self.training_history[d + '_init'] = [float(getattr(self.current_params, d))]

        if self.compute_target_hessian:
            self.training_history['hessian'] = []
            self.training_history['gradient'] = []
        self.training_history['size_history'] = []
        self.training_history['memory'] = []

        self.training_history['config'] = config

        self.keep_in_memory = keep_in_memory
        self.sim_seed_strategy = sim_seed_strategy
        if keep_in_memory:
            self.targets = {}

    def _norm_scale_for_scheme(self):
        if self.normalization_scheme == "sigmoid":
            return self.normalization_scale_sigmoid
        if self.normalization_scheme == "exp_log":
            return self.normalization_scale_exp_log
        return 1.0

    def _apply_linked_diffusion(self, params):
        if not self.link_diffusion:
            return params
        return apply_diffusion_link(params, anchor=self._diffusion_anchor)

    def setup_params(self):
        # When link_diffusion is on, apply_diffusion_link writes a JAX tracer
        # (tran_diff * ratio(eField)) into the derived-side field. That field
        # must be a real pytree leaf (pytree_node=True); otherwise Flax treats
        # every unique tracer as a new static and JAX recompiles every trace.
        params_for_grad = list(self.relevant_params_list)
        if self.link_diffusion:
            derived = "tran_diff" if self._diffusion_anchor == "long_diff" else "long_diff"
            if derived not in params_for_grad:
                params_for_grad.append(derived)
        Params = build_params_class(params_for_grad)
        ref_params = load_detector_properties(Params, self.detector_props, self.pixel_layouts)

        if self.set_params:
            _fitted = set(self.relevant_params_list) & set(self.set_params)
            if _fitted:
                raise ValueError(f"set_params must not include fitted parameters: {sorted(_fitted)}")
            logger.info(f"Applying global parameter overrides: {self.set_params}")
            ref_params = ref_params.replace(**{k: float(v) for k, v in self.set_params.items()})

        ref_params = ref_params.replace(
            electron_sampling_resolution=self.electron_sampling_resolution,
            number_pix_neighbors=self.number_pix_neighbors,
            signal_length=self.signal_length,
            time_window=self.signal_length)
        
        if self.lut_file is not None:
            self.response, ref_params = load_lut(self.lut_file, ref_params)
        
        params_to_apply = [
            "diffusion_in_current_sim",
            "mc_diff",
            "use_dedx_density",
            "dedx_density_mode",
            "flow_expectation_mode",
            "flow_quadrature_nodes",
            "flow_quadrature_y_clip",
        ]

        ref_params = ref_params.replace(**{key: getattr(self, key) for key in params_to_apply})
        ref_params = self._apply_linked_diffusion(ref_params)

        # Initialize Simulation Strategy
        if self.current_mode == 'lut':
            if self.probabilistic_sim:
                self.sim_strategy = LUTProbabilisticSimulation(self.response)
            else:
                self.sim_strategy = LUTSimulation(self.response)
        elif self.current_mode == 'parametrized':
            self.sim_strategy = ParametrizedSimulation()
        else:
             raise ValueError(f"Unknown mode {self.current_mode}")

        initial_params = {}

        if self.vary_init:
            logger.info("Running with random initial guess")
            for param in self.relevant_params_list:
                if self.normalization_scheme == "divide":
                    init_val = float(np.random.uniform(low=ranges[param]['down'], high=ranges[param]['up']))
                    norm_val = 1.0
                elif self.normalization_scheme == "exp_log":
                    norm_val = np.random.uniform(low=-1.0, high=1.0)
                    init_val = float(map_norm_to_phys(norm_val, param, scheme=self.normalization_scheme, scale=self._norm_scale_for_scheme()))
                else:
                    # For sigmoid, ±3 is close to bounds but avoids hard saturation.
                    norm_val = np.random.uniform(low=-3.0, high=3.0)
                    init_val = float(map_norm_to_phys(norm_val, param, scheme=self.normalization_scheme, scale=self._norm_scale_for_scheme()))
                initial_params[param] = init_val
                logger.info(f"vary_init: {param} = {init_val:.4f} (norm={norm_val:.3f})")

        elif len(self.set_init_params) > 0:
            if len(self.set_init_params) % 2 != 0:
                raise ValueError("Incorrect format for set_init_params!")
            for i_val in range(len(self.set_init_params)//2):
                param_name = self.set_init_params[2*i_val]
                param_val = self.set_init_params[2*i_val+1]
                initial_params[param_name] = float(param_val)

        self.current_params = ref_params.replace(**initial_params)
        self.current_params = self._apply_linked_diffusion(self.current_params)

        self.ref_params = ref_params

        self.params_normalization = ref_params.replace(**{key: getattr(self.current_params, key) if getattr(self.current_params, key) != 0. else 1. for key in self.relevant_params_list})
        if self.normalization_scheme == "divide":
            self.norm_params = ref_params.replace(**{key: 1. if getattr(self.current_params, key) != 0. else 0. for key in self.relevant_params_list})
        else:
            self.norm_params = ref_params.replace(**{
                key: float(map_phys_to_norm(getattr(self.current_params, key), key, scheme=self.normalization_scheme, scale=self._norm_scale_for_scheme()))
                for key in self.relevant_params_list
            })

        #Only do it now to not inpact current_params (ref_params?)
        #FIXME It's a problem if the noise parameters are to be fitted
        if not self.readout_noise_guess:
            logger.info("Not simulating electronics noise for guesses")
            self.current_params = remove_noise_from_params(self.current_params)
            self.params_normalization = remove_noise_from_params(self.params_normalization)
            self.norm_params = remove_noise_from_params(self.norm_params)

    def update_params(self):
        if self.normalization_scheme == "divide":
            new_physical_params = {
                key: getattr(self.norm_params, key) * getattr(self.params_normalization, key)
                for key in self.relevant_params_list
            }
        else:
            new_physical_params = {
                key: map_norm_to_phys(getattr(self.norm_params, key), key, scheme=self.normalization_scheme, scale=self._norm_scale_for_scheme())
                for key in self.relevant_params_list
            }
        self.current_params = self.ref_params.replace(**new_physical_params)
        self.current_params = self._apply_linked_diffusion(self.current_params)

    def make_target_sim(self):
        np.random.seed(self.target_seed)
        logger.info("Constructing target param simulation")

        self.target_params = {}

        if self.target_val_dict is not None:
            if set(self.relevant_params_list + self.shift_no_fit) != set(self.target_val_dict.keys()):
                logger.debug(set(self.relevant_params_list + self.shift_no_fit))
                logger.debug(set(self.target_val_dict.keys()))
                raise ValueError("Must specify all parameters if explicitly setting target")

            logger.info("Explicitly setting targets:")
            for param in self.target_val_dict.keys():
                param_val = self.target_val_dict[param]
                logger.info(f'{param}, target: {param_val}, init {getattr(self.current_params, param)}')    
                self.target_params[param] = param_val
        else:
            for param in self.relevant_params_list + self.shift_no_fit:
                if self.target_fixed_range is not None:
                    param_val = np.random.uniform(low=ranges[param]['nom']*(1.-self.target_fixed_range), 
                                                high=ranges[param]['nom']*(1.+self.target_fixed_range))
                else:
                    param_val = np.random.uniform(low=ranges[param]['down'], 
                                                high=ranges[param]['up'])

                logger.info(f'{param}, target: {param_val}, init {getattr(self.current_params, param)}')    
                self.target_params[param] = param_val
        self.target_params = self.ref_params.replace(**self.target_params)
        self.target_params = self._apply_linked_diffusion(self.target_params)
        # Target generation defaults to the original per-segment dEdx (no density
        # propagation). Set TGT_USE_DEDX_DENSITY=1 (and optionally
        # TGT_DEDX_DENSITY_MODE=flow) to run a closure test with target on the
        # same dEdx pipeline as the sim.
        _tgt_use_density = os.environ.get("TGT_USE_DEDX_DENSITY", "0") not in ("0", "", "false", "False")
        _tgt_density_mode = os.environ.get("TGT_DEDX_DENSITY_MODE", "histogram")
        self.target_params = self.target_params.replace(
            use_dedx_density=_tgt_use_density,
            dedx_density_mode=_tgt_density_mode,
        )
        logger.info(f"Target simulation: use_dedx_density={_tgt_use_density}, dedx_density_mode={_tgt_density_mode}")
        if not self.readout_noise_target:
            logger.info("Not simulating electronics noise for target")
            self.target_params = remove_noise_from_params(self.target_params)

    def get_simulated_target(self, target, i, evts_sim, regen=False):
        #Reading the reference
        if self.read_target:
            with open(target, 'rb') as f:
                loaded = jnp.load(f, allow_pickle=True)
                if 'event_id' in loaded:
                    mask = jnp.isin(loaded['event_id'], evts_sim)
                    ref_event = loaded['event_id'][mask]
                elif 'event' in loaded:
                    mask = jnp.isin(loaded['event'], evts_sim)
                    ref_event = loaded['event'][mask]
                else:
                    raise ValueError("No event_id or event in the target file")

                if not 'adcs' in loaded:
                    raise ValueError("No adcs in the target file")

                ref_adcs = loaded['adcs'][mask]
                if 'Q' in loaded:
                    ref_Q = loaded['Q'][mask]
                else:
                    ref_Q = adc2charge(ref_adcs, self.current_params)
    
                # switch x and z, to make z the drift
                # as x is the drift in data, and z is the drift in sim
                ref_pixel_x = loaded['z'][mask]
                ref_pixel_y = loaded['y'][mask]
                ref_pixel_z = loaded['x'][mask]
                ref_ticks = loaded['ticks'][mask]
                ref_hit_prob = jnp.ones(ref_adcs.shape[0]) #Assuming all hits are valid
        else:
            #Simulating the reference during the first epoch
            _tns = f'_tns{self.target_noise_seed}' if self.target_noise_seed else ''
            fname = 'target_' + self.out_label + '/batch' + str(i) + _tns + '_target.npz'
            if regen or not os.path.exists(fname):
                
                # Target generation should always produce "hits" (stochastic),
                # even if the fitting strategy is probabilistic.
                target_strategy = self.sim_strategy
                if isinstance(self.sim_strategy, LUTProbabilisticSimulation):
                    target_strategy = LUTSimulation(self.response)
                
                prediction = target_strategy.predict(self.target_params, target, self.tgt_track_fields, rngkey=i + 1 + 1_000_000 * self.target_noise_seed)
                
                ref_adcs = prediction['adcs']
                ref_pixel_x = prediction['pixel_x']
                ref_pixel_y = prediction['pixel_y']
                ref_pixel_z = prediction['pixel_z']
                ref_ticks = prediction['ticks']
                ref_hit_prob = prediction['hit_prob']
                ref_event = prediction['event']
                ref_pixel_id = prediction.get('hit_pixels', prediction.get('unique_pixels'))

                # embed_target = embed_adc_list(self.sim_target, target, pix_target, ticks_list_targ)
                #Saving the target for the batch
                #TODO: See if we have to do this for each event
                
                with open(fname, 'wb') as f:
                    jnp.savez(f, adcs=ref_adcs, pixel_x=ref_pixel_x, pixel_y=ref_pixel_y, pixel_z=ref_pixel_z, ticks=ref_ticks, hit_prob=ref_hit_prob, event=ref_event, pixel_id=ref_pixel_id)
                    if self.keep_in_memory:
                        self.targets[i] = (ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id)

            else:
                #Loading the target
                if self.keep_in_memory:
                    ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id = self.targets[i]
                else:
                    with open(fname, 'rb') as f:
                        loaded = jnp.load(f)
                        ref_adcs = loaded['adcs']
                        ref_pixel_x = loaded['pixel_x']
                        ref_pixel_y = loaded['pixel_y']
                        ref_pixel_z = loaded['pixel_z']
                        ref_ticks = loaded['ticks']
                        ref_event = loaded['event']
                        ref_hit_prob = loaded['hit_prob']
                        ref_pixel_id = loaded['pixel_id'] if 'pixel_id' in loaded else jnp.zeros_like(ref_adcs, dtype=int) # Fallback

        return ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id

    def get_batch_global_event_ids(self, dataloader, batch_idx, selected_tracks=None):
        dataset = getattr(dataloader, 'dataset', None)
        if dataset is not None and hasattr(dataset, 'get_batch_global_event_ids'):
            return jnp.asarray(dataset.get_batch_global_event_ids(batch_idx), dtype=jnp.int64)

        if selected_tracks is None:
            return jnp.empty((0,), dtype=jnp.int64)

        evt_idx = self.sim_track_fields.index(self.evt_id)
        return jnp.unique(selected_tracks[:, evt_idx]).astype(jnp.int64)

    def validate_track_batch_event_ids(self, track_batch, track_fields, context):
        evt_idx = track_fields.index(self.evt_id)
        event_ids = np.asarray(track_batch[:, evt_idx], dtype=np.int64)
        validate_local_event_ids(event_ids, context=context)
        validate_event_ids_for_packing(self.current_params, event_ids, kind="pixel", context=context)
        validate_event_ids_for_packing(self.current_params, event_ids, kind="bin", context=context)

    def load_checkpoint(self, checkpoint_path):
        with open(checkpoint_path, "rb") as f:
            loaded = pickle.load(f)

        if not isinstance(loaded, dict):
            raise ValueError(f"Checkpoint {checkpoint_path} does not contain a history dict")

        self.training_history = loaded
        self.total_iter = int(loaded.get('total_iter', 0))
        ckpt_norm_scheme = loaded.get('normalization_scheme')
        if ckpt_norm_scheme is not None and ckpt_norm_scheme != self.normalization_scheme:
            raise ValueError(
                f"Checkpoint normalization_scheme ({ckpt_norm_scheme}) does not match current setting "
                f"({self.normalization_scheme})"
            )

        norm_state = loaded.get('norm_params_state')
        current_state = loaded.get('current_params_state')
        opt_state = loaded.get('opt_state')

        if norm_state is None:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has no norm_params_state; "
                "old history-only pickle cannot be resumed exactly"
            )

        self.norm_params = restore_param_state(self.ref_params, norm_state)

        if current_state is not None:
            self.current_params = restore_param_state(self.ref_params, current_state)
        else:
            self.update_params()

        if opt_state is None:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has no opt_state; "
                "old history-only pickle cannot resume Adam/SGD state"
            )

        self.opt_state = opt_state
        self.resumed = True

    def save_checkpoint(self, total_iter):
        """Persist history plus resume-critical optimizer/parameter state."""
        self.total_iter = int(total_iter)
        self.training_history['checkpoint_version'] = 1
        self.training_history['total_iter'] = self.total_iter
        self.training_history['normalization_scheme'] = self.normalization_scheme
        self.training_history['normalization_scale_sigmoid'] = self.normalization_scale_sigmoid
        self.training_history['normalization_scale_exp_log'] = self.normalization_scale_exp_log
        self.training_history['norm_params_state'] = serialize_param_state(
            self.norm_params, self.relevant_params_list
        )
        self.training_history['current_params_state'] = serialize_param_state(
            self.current_params, self.relevant_params_list
        )
        if hasattr(self, 'opt_state'):
            self.training_history['opt_state'] = self.opt_state
        if self.resume_from is not None:
            self.training_history['resumed_from'] = self.resume_from
        if getattr(self, 'track_offset', False) and self._toff_index is not None:
            self.training_history['track_offsets_state'] = dict(d=self._toff.copy(), m=self._toff_m.copy(),
                                                                v=self._toff_v.copy(), t=self._toff_t.copy(),
                                                                event_ids=self._toff_ids.copy())

        with open(f'fit_result/{self.test_name}/history_iter{self.total_iter}_{self.out_label}.pkl', "wb") as f_history:
            pickle.dump(self.training_history, f_history)

    # ---------------- per-track sideways offsets (fix 1) ----------------
    def init_track_offsets(self, dataloader):
        """Allocate one 2-D offset (+ Adam moments) per global event id in the sim dataset."""
        dataset = getattr(dataloader, 'dataset', None)
        if dataset is None or not hasattr(dataset, 'get_batch_global_event_ids'):
            raise ValueError("track_offset needs a dataset with get_batch_global_event_ids")
        per_batch = dataset.get_batch_global_event_ids()
        all_ids = np.unique(np.concatenate([np.asarray(b, dtype=np.int64) for b in per_batch]))
        self._toff_ids = all_ids
        self._toff_index = {int(e): k for k, e in enumerate(all_ids)}
        self._toff_batch_idx = [np.array([self._toff_index[int(e)] for e in np.asarray(b, dtype=np.int64)], dtype=np.int64)
                                for b in per_batch]
        n = all_ids.size
        self._toff = np.zeros((n, 2), dtype=np.float64)
        self._toff_m = np.zeros((n, 2), dtype=np.float64)
        self._toff_v = np.zeros((n, 2), dtype=np.float64)
        self._toff_t = np.zeros((n,), dtype=np.int64)
        f = self.sim_track_fields
        self._toff_evt_col = f.index(self.evt_id)
        self._toff_cols = (np.array([f.index(c) for c in ('x', 'x_start', 'x_end') if c in f]),
                           np.array([f.index(c) for c in ('y', 'y_start', 'y_end') if c in f]))
        self.training_history.setdefault('track_offset_rms_iter', [])
        self.training_history.setdefault('track_offset_prefit', [])
        logger.info(f"track_offset: {n} tracks, lr {self.track_offset_lr} cm, prior {self.track_offset_prior} cm, "
                    f"prefit epochs {self.track_offset_prefit_epochs}, shifted columns {self._toff_cols}")

    def apply_track_offsets(self, tracks, offs):
        """Shift every segment by its track's offset; offs has one row per local event id of the batch.
        Returns (shifted tracks, per-segment shift). The tracks are shifted with the gradient stopped:
        a traced track array would make every derived quantity (drift times, ...) carry a tangent and
        the backward pass runs out of memory. The gradient enters only through the sub-pixel
        charge-sharing weights in simulate_drift_new (xy_shift)."""
        evt = jnp.clip(tracks[:, self._toff_evt_col].astype(jnp.int32), 0, offs.shape[0] - 1)
        o = offs[evt]
        oc = jax.lax.stop_gradient(o)
        tracks = tracks.at[:, self._toff_cols[0]].add(oc[:, 0:1])
        tracks = tracks.at[:, self._toff_cols[1]].add(oc[:, 1:2])
        return tracks, o

    def _predict(self, physical_params, tracks, rngkey, offs):
        if offs is None:
            return self.sim_strategy.predict(physical_params, tracks, self.sim_track_fields, rngkey)
        trk, shift = self.apply_track_offsets(tracks, offs)
        return self.sim_strategy.predict(physical_params, trk, self.sim_track_fields, rngkey, xy_shift=shift)

    def shifted_track_copies(self, tracks):
        """Fix 2: K copies of the batch, every track moved by its quadrature shift. The track frame
        comes from the principal axis of the segments' pixel-plane steps (sign-free):
        along = (cos phi, sin phi), perp = (-sin phi, cos phi), phi = atan2(2 Sxy, Sxx - Syy) / 2.
        The shifts are constants (no gradient)."""
        f = self.sim_track_fields
        evt = tracks[:, f.index(self.evt_id)].astype(jnp.int32)
        evt = jnp.clip(evt, 0, tracks.shape[0] - 1)
        dx = tracks[:, f.index('x_end')] - tracks[:, f.index('x_start')]
        dy = tracks[:, f.index('y_end')] - tracks[:, f.index('y_start')]
        n = tracks.shape[0]
        sxx = jax.ops.segment_sum(dx * dx, evt, num_segments=n)
        syy = jax.ops.segment_sum(dy * dy, evt, num_segments=n)
        sxy = jax.ops.segment_sum(dx * dy, evt, num_segments=n)
        phi = 0.5 * jnp.arctan2(2 * sxy, sxx - syy)[evt]
        c, s_ = jnp.cos(phi), jnp.sin(phi)
        cx = jnp.array([f.index(k) for k in ('x', 'x_start', 'x_end') if k in f])
        cy = jnp.array([f.index(k) for k in ('y', 'y_start', 'y_end') if k in f])
        out = []
        for u_perp, u_along in self._smix_pts:
            sx = -s_ * float(u_perp) + c * float(u_along)
            sy = c * float(u_perp) + s_ * float(u_along)
            t = tracks.at[:, cx].add(sx[:, None]).at[:, cy].add(sy[:, None])
            out.append(jax.lax.stop_gradient(t))
        return out

    def _norm_to_phys(self, norm_params_input):
        """Normalised fit parameters -> physical parameters (same mapping as compute_loss)."""
        if self.normalization_scheme == "divide":
            new_phys = {key: getattr(norm_params_input, key) * getattr(self.params_normalization, key)
                        for key in self.relevant_params_list}
        else:
            new_phys = {key: map_norm_to_phys(getattr(norm_params_input, key), key, scheme=self.normalization_scheme,
                                              scale=self._norm_scale_for_scheme())
                        for key in self.relevant_params_list}
        return self._apply_linked_diffusion(self.ref_params.replace(**new_phys))

    def _mixture_value_and_grad(self, x, to_phys, tracks, rngkey, target_data, with_grad=True):
        """Fix 2: loss (and gradient w.r.t. x) of the marginal LLHD of the weighted mixture of the
        shifted copies, at the memory cost of one copy:
          pass 1: every copy forward only -> per-copy terms T_k; loss = C(x, T_1..T_K) and its
                  cotangents dC/dT_k, dC/dx (C is the cheap combine step);
          pass 2: one copy at a time, VJP of T_k(x) with dC/dT_k; grad = dC/dx + sum_k VJP_k.
        The forward simulation is deterministic, so pass 2 reproduces pass 1's T_k. (Differentiating
        all copies at once keeps K copies of residuals and runs out of GPU memory; jax.checkpoint
        cannot be used because simulate_wfs needs concrete track positions.)"""
        ls = self.loss_strategy
        if not hasattr(ls, '_mllhd_combine') or getattr(ls, 'distance_metric', None) != 'marginal_llhd':
            raise ValueError("shift_marginal needs the dqdt_radial loss with distance_metric marginal_llhd")
        copies = self.shifted_track_copies(tracks)

        def copy_terms(xx, trk):
            p = to_phys(xx)
            pred = self.sim_strategy.predict(p, trk, self.sim_track_fields, rngkey)
            return ls._mllhd_copy_terms(p, pred, target_data)

        def combine(xx, terms):
            return ls._mllhd_combine(to_phys(xx), terms, self._smix_logw, target_data, None)

        terms = [jax.lax.stop_gradient(copy_terms(x, trk)) for trk in copies]
        if not with_grad:
            loss, aux = combine(x, terms)
            return loss, None, aux
        loss, vjp_c, aux = jax.vjp(combine, x, terms, has_aux=True)
        g_x, g_terms = vjp_c(jnp.ones_like(loss))
        grads = g_x
        for k, trk in enumerate(copies):
            _, vjp_k = jax.vjp(lambda xx, trk=trk: copy_terms(xx, trk), x)
            (g_k,) = vjp_k(g_terms[k])
            grads = jax.tree_util.tree_map(jnp.add, grads, g_k)
            del vjp_k
        return loss, grads, aux

    def batch_track_offsets(self, i):
        return jnp.asarray(self._toff[self._toff_batch_idx[i]], dtype=jnp.float32)

    def update_track_offsets(self, i, g_off, aux, n_hits_fallback, lr_scale=1.0, b1=0.9, b2=0.999, eps=1e-12):
        """Per-track Adam step on (loss gradient + prior gradient); the loss is a per-hit mean, so the
        prior |d|^2 / (2 s^2) on the NLL scale enters the loss scale divided by the batch's target hits."""
        idx = self._toff_batch_idx[i]
        n_hits = None
        if aux is not None and 'n_tgt_hits' in aux:
            n_hits = float(aux['n_tgt_hits'])
        if not n_hits or not np.isfinite(n_hits):
            n_hits = float(n_hits_fallback)
        d = self._toff[idx]
        g = np.asarray(g_off, dtype=np.float64)[:idx.size] + d / (self.track_offset_prior ** 2 * max(n_hits, 1.0))
        m = b1 * self._toff_m[idx] + (1 - b1) * g
        v = b2 * self._toff_v[idx] + (1 - b2) * g * g
        t = self._toff_t[idx] + 1
        m_hat = m / (1 - b1 ** t)[:, None]
        v_hat = v / (1 - b2 ** t)[:, None]
        self._toff[idx] = d - self.track_offset_lr * lr_scale * m_hat / (np.sqrt(v_hat) + eps)
        self._toff_m[idx], self._toff_v[idx], self._toff_t[idx] = m, v, t

    def track_offset_lr_scale(self, step):
        """Follow the shape of the main LR schedule (warm-up and decay), normalised to its peak."""
        if not getattr(self, 'learning_rates', None):
            return 1.0
        sched = self.learning_rates[self.relevant_params_list[0]]
        if not hasattr(self, '_toff_lr_peak'):
            self._toff_lr_peak = max(float(sched(k)) for k in range(0, 20001, 50)) or 1.0
        return float(sched(step)) / self._toff_lr_peak

    def compute_loss(self, tracks, i, ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id, with_loss=True, with_grad=True, with_hess=False, epoch=0, use_physical_params=False, track_offsets=None):
        # track_offsets: (n_local_events, 2) pixel-plane shifts of the sim tracks; when given, the gradient
        # w.r.t. them is stored in self.last_track_offset_grad (param grads are returned as before).
        self.last_track_offset_grad = None
        if self.probabilistic_sim:
            rngkey = None
        else:
            if self.sim_seed_strategy == "same":
                rngkey = i + 1
            elif self.sim_seed_strategy == "different":
                rngkey = -i - 1 #Need some offset otherwise batch 0 has same seed
            elif self.sim_seed_strategy == "different_epoch":
                rngkey = -i - 1 - epoch * 10000
            elif self.sim_seed_strategy == "random":
                rngkey = np.random.randint(0, 1000000)
            elif self.sim_seed_strategy == "constant":
                rngkey = 0
            else:
                raise ValueError("Unknown sim_seed_strategy. Must be same, different or random")

        assert(with_loss or with_grad)
        loss_val, grads, aux, hess, aux_hess = None, None, None, None, None

        target_data = {
            'adcs': ref_adcs,
            'pixel_x': ref_pixel_x,
            'pixel_y': ref_pixel_y,
            'pixel_z': ref_pixel_z,
            'ticks': ref_ticks,
            'hit_prob': ref_hit_prob,
            'event': ref_event,
            'pixel_id': ref_pixel_id
        }

        if use_physical_params:
            def loss_wrapper(physical_params, offs=track_offsets):
                physical_params = self._apply_linked_diffusion(physical_params)
                prediction = self._predict(physical_params, tracks, rngkey, offs)
                return self.loss_strategy.compute(physical_params, prediction, target_data)

            if self.shift_marginal is not None:
                if with_hess:
                    raise ValueError("with_hess is not available with shift_marginal")
                loss_val, grads, aux = self._mixture_value_and_grad(
                    self.current_params, self._apply_linked_diffusion, tracks, rngkey, target_data, with_grad)
                return loss_val, grads, aux, hess, aux_hess
            if with_grad and track_offsets is not None:
                (loss_val, aux), (grads, self.last_track_offset_grad) = value_and_grad(loss_wrapper, argnums=(0, 1), has_aux=True)(self.current_params, track_offsets)
            elif with_loss and with_grad:
                (loss_val, aux), grads = value_and_grad(loss_wrapper, has_aux=True)(self.current_params)
            elif with_loss:
                loss_val, aux = loss_wrapper(self.current_params)
            elif with_grad:
                grads, aux = grad(loss_wrapper, has_aux=True)(self.current_params)

            if with_hess:
                hess, aux_hess = jax.jacfwd(jax.jacrev(loss_wrapper, has_aux=True), has_aux=True)(self.current_params)
        else:
            def loss_wrapper(norm_params_input, offs=track_offsets):
                # Map from unconstrained space to physical space internally
                if self.normalization_scheme == "divide":
                    new_phys = {
                        key: getattr(norm_params_input, key) * getattr(self.params_normalization, key)
                        for key in self.relevant_params_list
                    }
                else:
                    new_phys = {
                        key: map_norm_to_phys(getattr(norm_params_input, key), key, scheme=self.normalization_scheme, scale=self._norm_scale_for_scheme())
                        for key in self.relevant_params_list
                    }
                physical_params = self.ref_params.replace(**new_phys)
                physical_params = self._apply_linked_diffusion(physical_params)
                prediction = self._predict(physical_params, tracks, rngkey, offs)
                return self.loss_strategy.compute(physical_params, prediction, target_data)

            if self.shift_marginal is not None:
                if with_hess:
                    raise ValueError("with_hess is not available with shift_marginal")
                loss_val, grads, aux = self._mixture_value_and_grad(
                    self.norm_params, self._norm_to_phys, tracks, rngkey, target_data, with_grad)
                return loss_val, grads, aux, hess, aux_hess

            # Differentiate with respect to norm_params (and the track offsets, if given)
            if with_grad and track_offsets is not None:
                (loss_val, aux), (grads, self.last_track_offset_grad) = value_and_grad(loss_wrapper, argnums=(0, 1), has_aux=True)(self.norm_params, track_offsets)
            elif with_loss and with_grad:
                (loss_val, aux), grads = value_and_grad(loss_wrapper, has_aux=True)(self.norm_params)
            elif with_loss:
                loss_val, aux = loss_wrapper(self.norm_params)
            elif with_grad:
                grads, aux = grad(loss_wrapper, has_aux=True)(self.norm_params)
 
            if with_hess:
                hess, aux_hess = jax.jacfwd(jax.jacrev(loss_wrapper, has_aux=True), has_aux=True)(self.norm_params)

        return loss_val, grads, aux, hess, aux_hess

    
    def prepare_fit(self):
        # Make a folder for the pixel target.
        # Do NOT rmtree an existing dir: multiple scan-array tasks (Ab, kb,
        # eField, tran_diff, long_diff, lifetime) share the same out_label
        # and therefore the same target cache. Wiping it on startup destroys
        # another concurrent task's in-progress `batch{i}_target.npz` files.
        # Target params are the nominal ones (via --scan_tgt_nom) so the
        # cache content is identical across concurrent tasks — safe to share.
        target_dir = 'target_' + self.out_label
        os.makedirs(target_dir, exist_ok=True)

        if not os.path.exists(f'fit_result/{self.test_name}'):
            os.makedirs(f'fit_result/{self.test_name}')

        if self.resume_from is not None and self.resumed:
            return

        for param in self.relevant_params_list:
            self.training_history[param] = []
            self.training_history[param+"_grad"] = []
            self.training_history[param+"_iter"] = []
        self.training_history['step_time'] = []
        self.training_history['losses_iter'] = []
        self.training_history['aux_iter'] = []

        if self._linked_derived is not None:
            self.training_history[self._linked_derived + "_iter"] = []

        # Include initial value in training history (if haven't loaded a checkpoint)
        for param in self.relevant_params_list:
            if len(self.training_history[param]) == 0:
                self.training_history[param].append(getattr(self.current_params, param))
                if not self.read_target:
                    self.training_history[param+'_target'].append(getattr(self.target_params, param))
            if len(self.training_history[param+"_iter"]) == 0:
                self.training_history[param+"_iter"].append(getattr(self.current_params, param))
        if not self.read_target:
            for param in self.shift_no_fit:
                if len(self.training_history[param+'_target']) == 0:
                    self.training_history[param+'_target'].append(getattr(self.target_params, param))

        if self._linked_derived is not None:
            d = self._linked_derived
            if len(self.training_history[d + "_iter"]) == 0:
                self.training_history[d + "_iter"].append(float(getattr(self.current_params, d)))
            if not self.read_target and len(self.training_history[d + '_target']) == 0:
                self.training_history[d + '_target'].append(float(getattr(self.target_params, d)))

    def fit(self, *args, **kwargs):
        raise NotImplementedError("Fit method not implemented. Use a derived class")

class GradientDescentFitter(ParamFitter):
    def __init__(self, optimizer_fn="Adam", max_clip_norm_val=False, clip_from_range=False,
                 lr_scheduler=None, optimizer=None, lr=None, lr_kw=None, epoch_size=1, **kwargs):
        super().__init__(**kwargs)

        # Supported first- and second-order optimizers.
        #   "Adam", "SGD"                  — legacy per-parameter optax paths,
        #                                    routed through optax.multi_transform.
        #   "PreAdam" (Preconditioned Adam)
        #                                  — full-matrix Adam variant. Maintains
        #                                    a K×K second-moment matrix (K =
        #                                    number of fit params) and precon-
        #                                    ditions gradients by V^(-1/2), so
        #                                    the update step is scale- and
        #                                    rotation-aware (the (Ab, τ)
        #                                    valley's inverse curvature is
        #                                    absorbed into V). Bypasses per-
        #                                    param LR; uses a single global LR.
        #   "DampedNewton" (Levenberg-Marquardt)
        #                                  — full-Hessian Newton with a
        #                                    damping term λI added for
        #                                    stability against noisy per-batch
        #                                    Hessians. Step = -(H + λI)^{-1}·g.
        #                                    Bypasses optax entirely; the fit
        #                                    loop computes the Hessian each
        #                                    iteration and calls a Newton step.
        self.optimizer_fn_name = optimizer_fn
        self._needs_hess = (optimizer_fn == "DampedNewton")
        # "Full-vector" optimizers bypass optax.multi_transform (which
        # routes each param through an independent optimizer). Grouping
        # them here so the branch below stays readable.
        self._full_vector_optimizers = ("PreAdam", "NatGrad", "DampedNewton")
        if optimizer_fn == "Adam":
            self.optimizer_fn = optax.adam
        elif optimizer_fn == "SGD":
            self.optimizer_fn = optax.sgd
        elif optimizer_fn == "PreAdam":
            # Full-matrix Adam. V^{-1/2}·m̂ via Newton-Schulz iteration
            # on GPU — no cusolver dependency, no CPU round-trip.
            self.optimizer_fn = None
        elif optimizer_fn == "NatGrad":
            # Natural-gradient / one-step-Newton preconditioning. Uses
            # V^{-1}·m̂ via jnp.linalg.solve (Cholesky solve on GPU).
            # Same streaming-covariance state as PreAdam, but a stronger
            # (Newton-like) preconditioning than Adam's √-scaled variant.
            self.optimizer_fn = None
        elif optimizer_fn == "DampedNewton":
            self.optimizer_fn = None
            # Damping strength. Fixed λ; could be made adaptive later.
            self._newton_damping = float(kwargs.pop("newton_damping", 1e-3))
        else:
            raise NotImplementedError(
                f"optimizer_fn must be one of Adam / SGD / PreAdam / "
                f"NatGrad / DampedNewton, got {optimizer_fn!r}"
            )

        self.max_clip_norm_val = max_clip_norm_val
        if self.max_clip_norm_val is not None:
            logger.info(f"Will clip gradient norm at {self.max_clip_norm_val}")

        self.clip_from_range = clip_from_range

        self.learning_rates = {}
        if lr_scheduler is not None and lr_kw is not None:
            lr_scheduler_fn = getattr(optax, lr_scheduler)
            logger.info(f"Using learning rate scheduler {lr_scheduler}")
        else:
            lr_scheduler_fn = optax.constant_schedule
            lr_kw = {}

        # Decay schedules default to one staircase step per epoch; lr_kw may
        # override transition_steps / staircase (e.g. per-iteration decay with
        # transition_begin to hold the peak first).
        decay_kw = {"transition_steps": epoch_size, "staircase": True, **lr_kw}
        if lr_scheduler_fn in (optax.exponential_decay, optax.warmup_exponential_decay_schedule):
            logger.info(f"LR decay kwargs: {decay_kw}")

        if self.relevant_params_dict is None:
            if lr is None:
                raise ValueError("Need to specify lr for params")
            else:
                if lr_scheduler_fn == optax.constant_schedule:
                    self.learning_rates = {par: lr_scheduler_fn(lr) for par in self.relevant_params_list}
                elif lr_scheduler_fn == optax.exponential_decay:
                    self.learning_rates = {par: lr_scheduler_fn(lr, **decay_kw) for par in self.relevant_params_list}
                elif lr_scheduler_fn == optax.warmup_exponential_decay_schedule:
                    self.learning_rates = {par: lr_scheduler_fn(peak_value=lr, **decay_kw) for par in self.relevant_params_list}
                else:
                    raise ValueError("The specified optimizer schedules are not yet supported")
        else:
            if lr_scheduler_fn == optax.constant_schedule:
                self.learning_rates = {key: lr_scheduler_fn(float(value)) for key, value in self.relevant_params_dict.items()}
            elif lr_scheduler_fn == optax.exponential_decay:
                self.learning_rates = {key: lr_scheduler_fn(float(value), **decay_kw) for key, value in self.relevant_params_dict.items()}
            elif lr_scheduler_fn == optax.warmup_exponential_decay_schedule:
                self.learning_rates = {key: lr_scheduler_fn(peak_value=float(value), **decay_kw) for key, value in self.relevant_params_dict.items()}
            else:
                raise ValueError("The specified optimizer schedules are not yet supported")

        
        # Set up optimizer -- can pass in directly, or construct as SGD from relevant params and/or lr

        if optimizer is None:
            if self.optimizer_fn_name in self._full_vector_optimizers:
                # Full-parameter-vector optimizers — bypass multi_transform
                # which routes each param through an independent optimizer.
                # Custom state initialization; standard optax state not used.
                self.optimizer = None       # signals custom path in process_grads
                if self.optimizer_fn_name in ("PreAdam", "NatGrad"):
                    # Same streaming-covariance state schema for both:
                    # m (K-vector), V (K×K), t (step count).
                    self.opt_state = self._preadam_init_state(self.norm_params)
                else:                       # DampedNewton
                    self.opt_state = None
                if self.max_clip_norm_val is not None:
                    self._clip_transform = optax.clip_by_global_norm(self.max_clip_norm_val)
                    self._clip_state = self._clip_transform.init(
                        extract_relevant_params(self.norm_params, self.relevant_params_list),
                    )
                else:
                    self._clip_transform = None
                    self._clip_state = None
            elif self.max_clip_norm_val is not None:
                self.optimizer = optax.chain(
                    optax.clip_by_global_norm(self.max_clip_norm_val),
                    optax.multi_transform({key: self.optimizer_fn(value) for key, value in self.learning_rates.items()},
                                {key: key for key in self.relevant_params_list})
                )
            else:
                self.optimizer = optax.chain(
                    optax.multi_transform({key: self.optimizer_fn(value) for key, value in self.learning_rates.items()},
                                {key: key for key in self.relevant_params_list})
                )
        else:
            raise ValueError("Passing directly optimizer is not supported")

        if self.optimizer is not None:
            self.opt_state = self.optimizer.init(extract_relevant_params(self.norm_params, self.relevant_params_list))

        if self.resume_from is not None:
            logger.info(f"Resuming from checkpoint {self.resume_from}")
            self.load_checkpoint(self.resume_from)

        self.training_history['optimizer_fn_name'] = self.optimizer_fn_name

    def clip_values(self, mini=0.01, maxi=100):
        cur_norm_values = extract_relevant_params(self.norm_params, self.relevant_params_list)
        cur_norm_values = {key: jnp.array(max(mini, min(maxi, val))) for key, val in cur_norm_values.items()}
        self.norm_params = self.norm_params.replace(**cur_norm_values)

    def clip_values_from_range(self):
        self.norm_params = self.norm_params.replace(
            **{key: jnp.array(max(ranges[key]['down']/getattr(self.params_normalization, key), min(ranges[key]['up']/getattr(self.params_normalization, key), getattr(self.norm_params, key)))) for key in self.relevant_params_list}
            )

    def apply_updates(self, params, update):
        setattr(self, params, getattr(self, params).replace(**{key: getattr(getattr(self, params), key) + val for key, val in update.items()}))

    @staticmethod
    def _flatten_param_dict(d, keys):
        """Concatenate a param-name → scalar-or-array dict into a flat 1-D
        vector in the fixed order `keys`. Returns (vec, shapes).

        Uses `jnp.shape()` (not `.shape`) so Python scalars — which is what
        `extract_relevant_params` returns for scalar Params fields via
        `getattr` — are handled the same as jnp arrays. `jnp.shape(0.5)`
        gives `()`; `jnp.reshape(0.5, (-1,))` gives `[0.5]`.
        """
        parts = [jnp.reshape(jnp.asarray(d[k]), (-1,)) for k in keys]
        shapes = [tuple(jnp.shape(d[k])) for k in keys]
        return jnp.concatenate(parts), shapes

    @staticmethod
    def _unflatten_to_param_dict(vec, keys, shapes):
        """Inverse of _flatten_param_dict. Preserves the scalar-vs-array
        distinction — a shape of `()` produces a 0-D jnp array."""
        out = {}
        idx = 0
        for k, shp in zip(keys, shapes):
            n = int(np.prod(shp)) if len(shp) else 1
            out[k] = jnp.reshape(vec[idx:idx + n], shp) if len(shp) else vec[idx]
            idx += n
        return out

    def _preadam_init_state(self, params):
        """State for full-matrix Adam: first moment vector, second-moment
        matrix, step count."""
        vec, _ = self._flatten_param_dict(
            extract_relevant_params(params, self.relevant_params_list),
            self.relevant_params_list,
        )
        K = int(vec.size)
        return dict(m=jnp.zeros(K), V=jnp.zeros((K, K)), t=jnp.array(0))

    @staticmethod
    def _matrix_inv_sqrt_ns(V, n_iters=15, eps=1e-8):
        """Compute V^{-1/2} for a small PSD matrix via Newton-Schulz iteration.

        Fully GPU-native (only uses `matmul` — no eigendecomposition and no
        cusolver dependency). Quadratic convergence; 15 iterations on a
        10×10 matrix is ~45 tiny matmuls, effectively free.

        Iteration:
            X ← V / ‖V‖_F      (scale so eigenvalues sit inside the unit
                                interval → ‖X − I‖ ≤ 1, which is Newton-
                                Schulz's convergence radius)
            Y ← I,   Z ← X
            repeat:
                T = ½(3·I − Z·Y)
                Y ← Y·T        (→ X^{-1/2})
                Z ← T·Z        (→ X^{1/2})
            V^{-1/2} = Y / √‖V‖_F

        ‖V‖_F ≥ λ_max for PSD V (Frobenius norm dominates spectral norm),
        so the normalized matrix has eigenvalues in (0, 1] and the
        iteration converges. Adding `eps·I` first keeps V strictly PD.
        """
        K = int(V.shape[0])
        I = jnp.eye(K, dtype=V.dtype)
        V_reg = V + eps * I
        scale = jnp.linalg.norm(V_reg, ord='fro')
        A = V_reg / scale
        # Iterate with jax.lax.fori_loop so the 15 iterations become one
        # XLA kernel instead of 15 Python-dispatched matmuls. This alone
        # removes ~2 ms of per-step overhead — the reason PreAdam was
        # ~2.5× slower than Adam.
        def body(_, carry):
            Y, Z = carry
            T = 0.5 * (3.0 * I - Z @ Y)
            return (Y @ T, T @ Z)
        Y, _Z = jax.lax.fori_loop(0, n_iters, body, (I, A))
        return Y / jnp.sqrt(scale)

    def _preadam_step(self, grads_dict, state, b1=0.9, b2=0.999, eps=1e-8):
        """Full-matrix Adam step. Returns (updates_dict, new_state).

        Update = `−lr(t) · V^{-1/2} · m̂`, computed on a K-vector in the
        flattened param space (K = number of fit params). PreAdam couples
        all params, so the per-param LR schedules aren't independent — we
        use the max of the per-param schedules as a single scalar. Setting
        per-param LRs still lets the caller down-weight specific params
        relative to each other (by shrinking their schedule).

        `V^{-1/2}` is computed by Newton-Schulz iteration on GPU (see
        `_matrix_inv_sqrt_ns`). No cusolver dependency, no CPU-GPU
        round-trip, exact `Adam-with-full-matrix` semantics.
        """
        keys = self.relevant_params_list
        g_vec, shapes = self._flatten_param_dict(grads_dict, keys)
        t = state['t'] + 1
        m = b1 * state['m'] + (1 - b1) * g_vec
        V = b2 * state['V'] + (1 - b2) * jnp.outer(g_vec, g_vec)
        m_hat = m / (1 - b1 ** t)
        V_hat = V / (1 - b2 ** t)
        Vinv_sqrt = self._matrix_inv_sqrt_ns(V_hat, n_iters=15, eps=eps)
        step_vec_dir = -(Vinv_sqrt @ m_hat)
        # Take the maximum per-param LR schedule at step t.
        lr_now = jnp.max(jnp.stack([self.learning_rates[k](t - 1) for k in keys]))
        step_vec = lr_now * step_vec_dir
        step_dict = self._unflatten_to_param_dict(step_vec, keys, shapes)
        return step_dict, dict(m=m, V=V, t=t)

    def _small_linear_solve(self, A, b):
        """K×K linear solve executed on CPU.

        Rationale: the GPU path routes ``jnp.linalg.solve`` through
        ``cusolver_getrf_ffi``, which is not registered on some CUDA/cuSOLVER
        runtimes (e.g. this container's setup) and raises
        ``XlaRuntimeError: UNIMPLEMENTED``. For K ≈ 6 the CPU cost is
        negligible and the CPU path has full ``getrf`` support.

        Inputs are explicitly ``device_put`` to CPU so downstream ops execute
        on CPU regardless of where ``A`` / ``b`` were originally allocated.
        """
        cpu = jax.devices("cpu")[0]
        A_cpu = jax.device_put(A, cpu)
        b_cpu = jax.device_put(b, cpu)
        return jnp.linalg.solve(A_cpu, b_cpu)

    def _natgrad_step(self, grads_dict, state, b1=0.9, b2=0.999, eps=1e-8):
        """Natural-gradient / full-Newton preconditioned step.

        Same state as PreAdam (running mean `m` and outer-product accumulated
        `V`), but the update direction is `V^{-1} · m̂` instead of
        `V^{-1/2} · m̂` — a full Newton-like preconditioner instead of
        Adam's √-scaled variant.

        Implementation: `V^{-1} · m̂ = V^{-1/2} · (V^{-1/2} · m̂)`, computed
        as two K-dim matvecs using the same GPU-native Newton-Schulz
        iteration that PreAdam uses. This keeps the entire step on GPU
        (only `matmul` used), avoiding the CPU-hosted linear-solve
        fallback in `_small_linear_solve` which costs a GPU→CPU→GPU
        round-trip per iteration (the reason earlier NatGrad runs took
        ~18 min per step on this container's jaxlib).

        Physical interpretation: near a minimum, log-likelihood loss
        gives `V ≈ E[gg^T] ≈ Fisher information ≈ Hessian`, so
        `V^{-1}·m̂` is the natural-gradient / one-step-Newton direction.
        Faster convergence than PreAdam near the optimum (quadratic
        rather than linear along the well-preconditioned directions);
        potentially more aggressive far from it.

        Compared to `DampedNewton`: no Hessian pass is needed. `V` is
        estimated from streaming gradient outer products, so peak memory
        is essentially the same as vanilla Adam.
        """
        keys = self.relevant_params_list
        g_vec, shapes = self._flatten_param_dict(grads_dict, keys)
        t = state['t'] + 1
        m = b1 * state['m'] + (1 - b1) * g_vec
        V = b2 * state['V'] + (1 - b2) * jnp.outer(g_vec, g_vec)
        m_hat = m / (1 - b1 ** t)
        V_hat = V / (1 - b2 ** t)
        # V^{-1} · m̂ = V^{-1/2} · V^{-1/2} · m̂, applied as two matvecs.
        Vinv_sqrt = self._matrix_inv_sqrt_ns(V_hat, n_iters=15, eps=eps)
        step_vec_dir = -(Vinv_sqrt @ (Vinv_sqrt @ m_hat))
        lr_now = jnp.max(jnp.stack([self.learning_rates[k](t - 1) for k in keys]))
        step_vec = lr_now * step_vec_dir
        step_dict = self._unflatten_to_param_dict(step_vec, keys, shapes)
        return step_dict, dict(m=m, V=V, t=t)

    def _newton_step(self, grads_dict, hess_pytree, lr_scale=1.0):
        """Levenberg-Marquardt Newton step.

        `hess_pytree` is what `jax.jacfwd(jax.jacrev(loss_wrapper))(norm_params)`
        returns — a `Params[Params]` object where the outer level indexes the
        first-derivative parameter and the inner level the second. Each leaf
        is a scalar d²f/dp_i/dp_j. This uses **attribute access**, not
        subscripting, since `Params` is a NamedTuple-like container. If
        JAX ever returns a plain dict instead (older versions, or a
        different `Params` implementation), we fall back to `[k]` indexing.

        The Hessian is dense over *all* model params, but we only care about
        the K × K sub-block spanned by the fit parameters. We extract that
        sub-block, symmetrize (JAX autodiff isn't guaranteed bit-symmetric),
        LM-damp with `newton_damping`, and solve for the step direction.
        """
        keys = self.relevant_params_list
        K = len(keys)
        g_vec, shapes = self._flatten_param_dict(grads_dict, keys)

        def _get(pytree, name):
            # Handles both attribute-style pytrees (Params NamedTuple,
            # dataclasses.dataclass, flax.struct, equinox modules) and
            # plain dicts.
            try:
                return getattr(pytree, name)
            except AttributeError:
                return pytree[name]

        H = jnp.stack([
            jnp.stack([jnp.reshape(_get(_get(hess_pytree, k_out), k_in), ())
                       for k_in in keys])
            for k_out in keys
        ])
        H_sym = 0.5 * (H + H.T)                     # symmetrize
        # See _small_linear_solve: keep the K×K solve off the GPU LU path
        # to avoid missing cusolver_getrf_ffi custom-call implementations.
        step_vec = -self._small_linear_solve(
            H_sym + self._newton_damping * jnp.eye(K), g_vec,
        )
        # Optional overall LR scaling on Newton steps (default 1). Useful
        # to keep the very first step from over-shooting when the damped
        # Hessian is still noisy.
        step_dict = self._unflatten_to_param_dict(lr_scale * step_vec, keys, shapes)
        return step_dict

    def process_grads(self, grads, hess=None):
        # We extract only the relevant parameters to pass to the optimizer
        relevant_grads = extract_relevant_params(grads, self.relevant_params_list)

        leaves = jax.tree_util.tree_leaves(relevant_grads)
        if any(jnp.isnan(leaf).any() for leaf in leaves):
            logger.warning("Got NaN gradients! Skipping update for this batch")
            return relevant_grads

        if self.normalization_scheme == "divide":
            relevant_grads = {
                key: relevant_grads[key] * getattr(self.params_normalization, key)
                for key in self.relevant_params_list
            }

        # Dispatch to the appropriate optimizer path.
        if self.optimizer_fn_name in self._full_vector_optimizers:
            # Optional global-norm clip applied to the raw gradient before
            # the custom preconditioner runs (matches Adam/SGD behavior).
            if self._clip_transform is not None:
                relevant_grads, self._clip_state = self._clip_transform.update(
                    relevant_grads, self._clip_state,
                )
            if self.optimizer_fn_name == "PreAdam":
                updates, self.opt_state = self._preadam_step(relevant_grads, self.opt_state)
            elif self.optimizer_fn_name == "NatGrad":
                updates, self.opt_state = self._natgrad_step(relevant_grads, self.opt_state)
            else:  # DampedNewton
                if hess is None:
                    raise RuntimeError(
                        "DampedNewton requires a Hessian; the fit loop must "
                        "call compute_loss(..., with_hess=True) and pass "
                        "hess into process_grads(). Check the loop wiring."
                    )
                # Hessian returned by compute_loss is nested: hess[k_out][k_in].
                updates = self._newton_step(relevant_grads, hess)
        else:
            # Legacy Adam / SGD via optax multi_transform.
            updates, self.opt_state = self.optimizer.update(relevant_grads, self.opt_state)

        # Apply the updates directly to the unconstrained norm_params
        self.apply_updates('norm_params', updates)

        if self.normalization_scheme == "divide" and self.clip_from_range:
            self.clip_values_from_range()

        # Re-map unconstrained values to physical values for the next simulation step
        self.update_params()
        
        return relevant_grads

    # def process_grads(self, grads):
    #     scaled_grads = {key: getattr(grads, key)*getattr(self.params_normalization, key) for key in self.relevant_params_list}
    #     leaves = jax.tree_util.tree_leaves(grads)
    #     hasNaN = any(jnp.isnan(leaf).any() for leaf in leaves)
    #     if hasNaN:
    #         logger.warning("Got NaN gradients! Skipping update for this batch")
    #     else:
    #         updates, self.opt_state = self.optimizer.update(scaled_grads, self.opt_state)
    #         # self.current_params = update_params(self.norm_params, updates)
    #         self.apply_updates('norm_params', updates)
    #         if self.clip_from_range:
    #             #Clipping param values
    #             self.clip_values_from_range()
    #         self.update_params()
    #     return scaled_grads

    def add_grads(self, g1, g2):
        return jax.tree_util.tree_map(lambda a, b: a + b, g1, g2)

    def prefit_track_offsets(self, dataloader_sim, target):
        """Offset-only passes over all batches at the initial parameters, before the parameter fit.
        Each track gets one update per pass; the step size falls linearly from lr to lr/10."""
        n_ep = self.track_offset_prefit_epochs
        for ep in range(n_ep):
            lr_scale = 1.0 - 0.9 * ep / max(n_ep - 1, 1)
            indices = np.arange(len(dataloader_sim))
            np.random.default_rng(10_000 + ep).shuffle(indices)
            losses = []
            for i in tqdm(indices, desc=f"track-offset prefit {ep}"):
                trk = jax.device_put(dataloader_sim[i].reshape(-1, len(self.sim_track_fields)))
                evts_sim = self.get_batch_global_event_ids(dataloader_sim, i, trk)
                this_target = target if self.read_target else jax.device_put(target[i].reshape(-1, len(self.tgt_track_fields)))
                ref = self.get_simulated_target(this_target, i, evts_sim, regen=False)
                loss_val, _, aux, _, _ = self.compute_loss(trk, i, *ref, epoch=0, with_loss=True, with_grad=True,
                                                           track_offsets=self.batch_track_offsets(i))
                self.update_track_offsets(i, self.last_track_offset_grad, aux, jnp.sum(ref[0] > 0), lr_scale=lr_scale)
                losses.append(float(loss_val))
            rms = float(np.sqrt(np.mean(self._toff ** 2)))
            self.training_history['track_offset_prefit'].append({'epoch': ep, 'mean_loss': float(np.mean(losses)), 'offset_rms': rms,
                                                                 'lr_scale': lr_scale, 'd': self._toff.astype(np.float32).copy()})
            logger.info(f"track-offset prefit epoch {ep}: mean loss {np.mean(losses):.6f}, offset rms {rms:.4f} cm")

    def fit(self, dataloader_sim, target, epochs=300, iterations=None, save_freq=10, print_freq=1):

        self.prepare_fit()

        start_iter = self.total_iter if self.resume_from is not None else 0

        if iterations is not None:
            pbar_total = iterations
        else:
            pbar_total = len(dataloader_sim) * epochs

        total_iter = start_iter
        target_iter = start_iter + iterations if iterations is not None else None

        # self.prepare_fit()

        # if iterations is not None:
        #     pbar_total = iterations
        # else:
        #     pbar_total = len(dataloader_sim) * epochs

        if not self.read_target:
            # If explicit number of iterations, scale epochs accordingly
            if len(dataloader_sim) != len(target):
                raise Exception("Sim and target inputs do not match in size. Panic.")

        if iterations is not None:
            epochs = iterations // len(dataloader_sim) + 1

        if self.track_offset:
            self.init_track_offsets(dataloader_sim)
            st = self.training_history.get('track_offsets_state')
            if self.resumed and st is not None:
                self._toff, self._toff_m, self._toff_v, self._toff_t = (np.array(st[k]) for k in ('d', 'm', 'v', 't'))
                logger.info("track_offset: restored offsets from checkpoint")
            elif self.track_offset_prefit_epochs > 0:
                self.prefit_track_offsets(dataloader_sim, target)

        # The training loop
        # total_iter = 0
        terminate_fit = False
        with tqdm(total=pbar_total) as pbar:
            for epoch in range(epochs):
                if terminate_fit:
                    break
                logger.info(f"epoch {epoch}")

                # shuffle batches
                indices = np.arange(len(dataloader_sim))
                if self.shuffle_bt:
                    rng = np.random.default_rng(self.shuffle_seed + epoch)
                    rng.shuffle(indices)

                for i_bt, i in enumerate(indices):
                    start_time = time()

                    # sim
                    selected_tracks_bt_sim = dataloader_sim[i].reshape(-1, len(self.sim_track_fields))
                    self.validate_track_batch_event_ids(selected_tracks_bt_sim, self.sim_track_fields, f"sim batch {i}")
                    selected_tracks_sim = jax.device_put(selected_tracks_bt_sim)
                    evts_sim = self.get_batch_global_event_ids(dataloader_sim, i, selected_tracks_sim)

                    # target
                    if not self.read_target:
                        selected_tracks_bt_tgt = target[i].reshape(-1, len(self.tgt_track_fields))
                        self.validate_track_batch_event_ids(selected_tracks_bt_tgt, self.tgt_track_fields, f"target batch {i}")
                        this_target = jax.device_put(selected_tracks_bt_tgt)
                    else:
                        this_target = target
                    ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id = self.get_simulated_target(this_target, i, evts_sim, regen=False)

                    # loss (+ Hessian when the optimizer needs one)
                    _with_hess = self._needs_hess
                    loss_val, grads, aux, hess, _ = self.compute_loss(
                        selected_tracks_sim, i,
                        ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z,
                        ref_ticks, ref_hit_prob, ref_event, ref_pixel_id,
                        epoch=epoch, with_loss=True, with_grad=True,
                        with_hess=_with_hess,
                        track_offsets=(self.batch_track_offsets(i) if self.track_offset else None),
                    )
                    if self.track_offset:
                        self.update_track_offsets(i, self.last_track_offset_grad, aux, jnp.sum(ref_adcs > 0),
                                                  lr_scale=self.track_offset_lr_scale(total_iter))
                        self.training_history['track_offset_rms_iter'].append(float(np.sqrt(np.mean(self._toff ** 2))))

                    # split the code, ugly, but no additional operation if there's no averaging
                    if self.sz_mini_bt > 1:
                        # initialize batch grads and mean
                        if i_bt == 0:
                            summed_grads = jax.tree_util.tree_map(jnp.zeros_like, grads)
                            bt_loss = []

                        summed_grads = self.add_grads(summed_grads, grads)
                        bt_loss.append(loss_val.item())

                        if i_bt != 0 and i_bt % self.sz_mini_bt == 0:
                            update_grads = jax.tree_util.tree_map(lambda x: x / self.sz_mini_bt, summed_grads)
                            avg_loss = np.mean(bt_loss)
 
                            modified_grads = self.process_grads(update_grads, hess=(hess if self._needs_hess else None)) #Grads are modified ans applied in this function
                            stop_time = time()

                            for param in self.relevant_params_list:
                                self.training_history[param+"_grad"].append(modified_grads[param].item())
                            self.training_history['step_time'].append(stop_time - start_time)

                            self.training_history['losses_iter'].append(avg_loss) # type: ignore
                            aux_serializable = {k: serialize_value(v) for k, v in aux.items()} if aux is not None else {}
                            self.training_history['aux_iter'].append(aux_serializable) # type: ignore
                            for param in self.relevant_params_list:
                                #TODO: Need to check why this is not consistent
                                if type(getattr(self.current_params, param)) == float:
                                    self.training_history[param + '_iter'].append(getattr(self.current_params, param))
                                else:
                                    self.training_history[param + '_iter'].append(getattr(self.current_params, param).item())

                            if self._linked_derived is not None:
                                d = self._linked_derived
                                dv = getattr(self.current_params, d)
                                self.training_history[d + '_iter'].append(dv if type(dv) == float else dv.item())

                            self.training_history['size_history'].append(get_size_history())

                            if jax.devices()[0].platform == 'gpu':
                                self.training_history['memory'].append(jax.devices("gpu")[0].memory_stats())

                            if iterations is not None:
                                if total_iter % print_freq == 0:
                                    for param in self.relevant_params_list:
                                        logger.info(f"{param} {getattr(self.current_params,param)} {modified_grads[param]}")

                            # zero-ing out the grads and loss
                            summed_grads = jax.tree_util.tree_map(jnp.zeros_like, grads)
                            bt_loss = []
                    else:

                        modified_grads = self.process_grads(grads, hess=(hess if self._needs_hess else None)) #Grads are modified ans applied in this function

                        stop_time = time()

                        for param in self.relevant_params_list:
                            self.training_history[param+"_grad"].append(modified_grads[param].item())
                        self.training_history['step_time'].append(stop_time - start_time)

                        self.training_history['losses_iter'].append(loss_val.item()) # type: ignore
                        aux_serializable = {k: serialize_value(v) for k, v in aux.items()} if aux is not None else {}
                        for param in self.relevant_params_list:
                            #TODO: Need to check why this is not consistent
                            if type(getattr(self.current_params, param)) == float:
                                self.training_history[param + '_iter'].append(getattr(self.current_params, param))
                            else:
                                self.training_history[param + '_iter'].append(getattr(self.current_params, param).item())

                        if self._linked_derived is not None:
                            d = self._linked_derived
                            dv = getattr(self.current_params, d)
                            self.training_history[d + '_iter'].append(dv if type(dv) == float else dv.item())

                        self.training_history['size_history'].append(get_size_history())
                        if jax.devices()[0].platform == 'gpu':
                            self.training_history['memory'].append(jax.devices("gpu")[0].memory_stats())

                        if iterations is not None:
                            if total_iter % print_freq == 0:
                                for param in self.relevant_params_list:
                                    logger.info(f"{param} {getattr(self.current_params,param)} {modified_grads[param]}")
                            
                    if iterations is not None:
                        if total_iter % save_freq == 0:
                            self.save_checkpoint(total_iter)

                            if os.path.exists(f'fit_result/{self.test_name}/history_iter{total_iter-save_freq}_{self.out_label}.pkl'):
                                os.remove(f'fit_result/{self.test_name}/history_iter{total_iter-save_freq}_{self.out_label}.pkl')

                    total_iter += 1
                    self.total_iter = total_iter
                    pbar.update(1)
                    
                    if target_iter is not None:
                        if total_iter >= target_iter:
                            self.save_checkpoint(total_iter)

                            if os.path.exists(f'fit_result/{self.test_name}/history_iter{total_iter-save_freq}_{self.out_label}.pkl'):
                                os.remove(f'fit_result/{self.test_name}/history_iter{total_iter-save_freq}_{self.out_label}.pkl')

                            if os.path.exists('target_' + self.out_label):
                                shutil.rmtree('target_' + self.out_label, ignore_errors=True)

                            terminate_fit = True
                            break

            self.save_checkpoint(total_iter)

            if os.path.exists(f'fit_result/{self.test_name}/history_iter{total_iter-save_freq}_{self.out_label}.pkl'):
                os.remove(f'fit_result/{self.test_name}/history_iter{total_iter-save_freq}_{self.out_label}.pkl')

            if os.path.exists('target_' + self.out_label):
                shutil.rmtree('target_' + self.out_label, ignore_errors=True)

            # libcudart.cudaProfilerStop()


class LikelihoodProfiler(ParamFitter):
    def __init__(self, scan_tgt_nom=False, scan_inv_halfwidth=None, scan_init_in_target=False, **kwargs):
        self.scan_tgt_nom = scan_tgt_nom
        # scan_inv_halfwidth: if set, scan each parameter on a grid that is
        # uniform in 1/x and centred on the target value, 1/x_tgt ± halfwidth,
        # instead of the default uniform grid over [down, up].
        self.scan_inv_halfwidth = scan_inv_halfwidth
        # scan_init_in_target: copy the --set_init_params values of parameters
        # that are not scanned into the target too, so they sit at "truth"
        # (identical in sim and target) while the scanned parameter moves.
        self.scan_init_in_target = scan_init_in_target
        super().__init__(**kwargs)
        

    def make_target_sim(self, seed=2, fixed_range=None):
        if self.scan_tgt_nom:
            target_params = {}
            logger.info("Using the fitter in a gradient profile mode. Setting targets to nominal values")
            for param in self.relevant_params_list:
                target_params[param] = ranges[param]['nom']
            self.target_params = self.ref_params.replace(**target_params)
            self.target_params = self._apply_linked_diffusion(self.target_params)
            # Same env-var override as make_target_sim above (see comment there).
            _tgt_use_density = os.environ.get("TGT_USE_DEDX_DENSITY", "0") not in ("0", "", "false", "False")
            _tgt_density_mode = os.environ.get("TGT_DEDX_DENSITY_MODE", "histogram")
            self.target_params = self.target_params.replace(
                use_dedx_density=_tgt_use_density,
                dedx_density_mode=_tgt_density_mode,
            )
            logger.info(f"Target simulation: use_dedx_density={_tgt_use_density}, dedx_density_mode={_tgt_density_mode}")
            if not self.readout_noise_target:
                logger.info("Not simulating electronics noise for target")
                self.target_params = remove_noise_from_params(self.target_params)
        else:
            super().make_target_sim()

        if self.scan_init_in_target and len(self.set_init_params) > 0:
            fixed = {}
            for i_val in range(len(self.set_init_params)//2):
                name = self.set_init_params[2*i_val]
                if name not in self.relevant_params_list:
                    fixed[name] = float(self.set_init_params[2*i_val+1])
            logger.info(f"Fixing non-scanned params in target to init values: {fixed}")
            self.target_params = self._apply_linked_diffusion(self.target_params.replace(**fixed))

    def _scan_grid(self, param, nb_steps):
        if self.scan_inv_halfwidth is None:
            lower = ranges[param]['down']
            upper = ranges[param]['up']
            return [lower + k*(upper - lower)/(nb_steps - 1) for k in range(nb_steps)]
        inv_tgt = 1.0/float(getattr(self.target_params, param))
        inv_pts = [inv_tgt + self.scan_inv_halfwidth*(2.0*k/(nb_steps - 1) - 1.0) for k in range(nb_steps)]
        if min(inv_pts) <= 0:
            raise ValueError(f"scan_inv_halfwidth={self.scan_inv_halfwidth} reaches 1/{param} <= 0 (1/target={inv_tgt})")
        return [1.0/v for v in inv_pts]

    def fit(self, dataloader_sim, target, iterations=100, **kwargs):

        self.prepare_fit()

        logger.info("Using the fitter in a gradient profile mode. The sampling will follow a regular grid.")
        logger.warning(f"Arguments {kwargs} are ignored in this mode.")

        nb_var_params = len(self.relevant_params_list)
        logger.info(f"{nb_var_params} parameters are to be scanned.")
        nb_steps = iterations
        logger.info(f"Each parameter will be scanned with {nb_steps} steps")

        self.ref_params = self.current_params

        for i in range(len(dataloader_sim)):
            logger.info(f"Batch {i}/{len(target)}")

            # sim
            selected_tracks_bt_sim = dataloader_sim[i].reshape(-1, len(self.sim_track_fields))
            self.validate_track_batch_event_ids(selected_tracks_bt_sim, self.sim_track_fields, f"sim batch {i}")
            selected_tracks_sim = jax.device_put(selected_tracks_bt_sim)
            evts_sim = self.get_batch_global_event_ids(dataloader_sim, i, selected_tracks_sim)

            # target
            if not self.read_target:
                selected_tracks_bt_tgt = target[i].reshape(-1, len(self.tgt_track_fields))
                self.validate_track_batch_event_ids(selected_tracks_bt_tgt, self.tgt_track_fields, f"target batch {i}")
                this_target = jax.device_put(selected_tracks_bt_tgt)
            else:
                this_target = target
            ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id = self.get_simulated_target(this_target, i, evts_sim, regen=False)

            for param in self.relevant_params_list:
                grid = self._scan_grid(param, nb_steps)
                if i == 0:
                    logger.info(f"Scan grid for {param}: {grid}")

                for iter in tqdm(range(nb_steps)):
                    start_time = time()
                    new_param_values = {param: grid[iter]}
                    self.current_params = self.ref_params.replace(**new_param_values)
                    self.current_params = self._apply_linked_diffusion(self.current_params)
                    loss_val, grads, aux, _, _ = self.compute_loss(selected_tracks_sim, i, ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id, with_loss=True, with_grad=True, use_physical_params=True)

                    stop_time = time()

                    for par in self.relevant_params_list:
                        self.training_history[par+"_grad"].append(getattr(grads, par).item())
                    self.training_history['step_time'].append(stop_time - start_time)

                    self.training_history['losses_iter'].append(loss_val.item()) # type: ignore
                    aux_serializable = {k: serialize_value(v) for k, v in aux.items()} if aux is not None else {}
                    self.training_history['aux_iter'].append(aux_serializable) # type: ignore
                    for par in self.relevant_params_list:
                        #TODO: Need to check why this is not consistent
                        if type(getattr(self.current_params, par)) == float:
                            self.training_history[par + '_iter'].append(getattr(self.current_params, par))
                        else:
                            self.training_history[par + '_iter'].append(getattr(self.current_params, par).item())

                    self.training_history['size_history'].append(get_size_history())
                    if jax.devices()[0].platform == 'gpu':
                        self.training_history['memory'].append(jax.devices("gpu")[0].memory_stats())

                with open(f'fit_result/{self.test_name}/history_{param}_batch{i}_{self.out_label}.pkl', "wb") as f_history:
                    pickle.dump(self.training_history, f_history)
                if os.path.exists(f'fit_result/{self.test_name}/history_{param}_batch{i-1}_{self.out_label}.pkl'):
                    os.remove(f'fit_result/{self.test_name}/history_{param}_batch{i-1}_{self.out_label}.pkl')

        if os.path.exists('target_' + self.out_label):
            shutil.rmtree('target_' + self.out_label, ignore_errors=True)

class MinuitFitter(ParamFitter):
    def __init__(self, separate_fits=True, minimizer_strategy=1, minimizer_tol=1e-5, **kwargs):
        super().__init__(**kwargs)

        self.separate_fits = separate_fits
        self.minimizer_strategy = minimizer_strategy
        self.minimizer_tol = minimizer_tol

    def configure_minimizer(self, loss_wrapper, grad_wrapper=None,):
        self.minimizer = iminuit.Minuit(
            loss_wrapper,
            [getattr(self.current_params, param) for param in self.relevant_params_list],
            grad=grad_wrapper,
            name=self.relevant_params_list
        )
        for param in self.relevant_params_list:
            lower = ranges[param]['down']
            upper = ranges[param]['up']

            self.minimizer.limits[param] = (lower, upper)
            self.minimizer.errors[param] = (upper - lower)/10.
            self.minimizer.fixed[param] = False
        
        self.minimizer.strategy = self.minimizer_strategy  # 0, 1 or 2. Maybe, on 0, it doesn't use the grad func? Try out
        self.minimizer.errordef = 1  # definition of "1 sigma": 0.5 for NLL, 1 for chi2
        self.minimizer.tol = (  # stopping value, EDM < tol
            self.minimizer_tol / 0.002 / 1  # iminuit multiplies by default with 0.002
        )
        self.minimizer.print_level = 3  # 0, 1 or 2. Verbosity level

    def prepare_fit(self):
        self.training_history["minuit_result"] = []
        return super().prepare_fit()

    def push_minuit_result(self, result):
        result_dict = {
            "fval": result.fval,
            "edm": result.fmin.edm,
            "covariance": result.covariance,
            "params": result.values.to_dict(),
            "errors": result.errors.to_dict(),
            "valid": result.valid,
        }
        self.training_history["minuit_result"].append(result_dict)
        if jax.devices()[0].platform == 'gpu':
            self.training_history['memory'].append(jax.devices("gpu")[0].memory_stats())

    def fit(self, dataloader_sim, target, **kwargs):
        self.prepare_fit()
        logger.info("Using the fitter in a Minuit mode.")
        logger.warning(f"Arguments {kwargs} are ignored in this mode.")

        logger.info(f"Running in {'separate' if self.separate_fits else 'joint'} fit mode")

        def get_target(self, i, evts_sim, target):
            if not self.read_target:
                selected_tracks_bt_tgt = target[i].reshape(-1, len(self.tgt_track_fields))
                this_target = jax.device_put(selected_tracks_bt_tgt)
            else:
                this_target = target
            ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id = self.get_simulated_target(this_target, i, evts_sim, regen=False)
            return ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id

        if self.separate_fits:
            for i in range(len(dataloader_sim)):
                logger.info(f"Batch {i}/{len(dataloader_sim)}")
                start_time = time()

                # sim
                selected_tracks_bt_sim = dataloader_sim[i].reshape(-1, len(self.sim_track_fields))
                self.validate_track_batch_event_ids(selected_tracks_bt_sim, self.sim_track_fields, f"sim batch {i}")
                selected_tracks_sim = jax.device_put(selected_tracks_bt_sim)
                evts_sim = self.get_batch_global_event_ids(dataloader_sim, i, selected_tracks_sim)

                # target
                if not self.read_target:
                    selected_tracks_bt_tgt = target[i].reshape(-1, len(self.tgt_track_fields))
                    self.validate_track_batch_event_ids(selected_tracks_bt_tgt, self.tgt_track_fields, f"target batch {i}")
                    this_target = jax.device_put(selected_tracks_bt_tgt)
                else:
                    this_target = target
                ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id = self.get_simulated_target(this_target, i, evts_sim, regen=False)

                def loss_wrapper(args): # type: ignore
                    # Update the current params with the new values
                    self.current_params = self.current_params.replace(**{key: args[i] for i, key in enumerate(self.relevant_params_list)})
                    self.current_params = self._apply_linked_diffusion(self.current_params)
                    loss_val, _, _ , _, _= self.compute_loss(selected_tracks_sim, i, ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id, with_grad=False, use_physical_params=True)
                    return loss_val

                def grad_wrapper(args): # type: ignore
                    # Update the current params with the new values
                    self.current_params = self.current_params.replace(**{key: args[i] for i, key in enumerate(self.relevant_params_list)})
                    self.current_params = self._apply_linked_diffusion(self.current_params)
                    _, grads, _, _, _ = self.compute_loss(selected_tracks_sim, i, ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id, with_loss=False, use_physical_params=True)
                    return [getattr(grads, key) for key in self.relevant_params_list]

                self.configure_minimizer(loss_wrapper, grad_wrapper)
                result = self.minimizer.migrad()

                stop_time = time()
                self.training_history['step_time'].append(stop_time - start_time)
                self.push_minuit_result(result)

        else:
            # Joint fit
            def loss_wrapper(args):
                logger.debug(f"Loss wrapper called with args: {args}")
                # Update the current params with the new values

                self.current_params = self.current_params.replace(**{key: args[i] for i, key in enumerate(self.relevant_params_list)})
                self.current_params = self._apply_linked_diffusion(self.current_params)
                tot_loss = 0
                for i in range(len(dataloader_sim)):
                    # sim
                    selected_tracks_bt_sim = dataloader_sim[i].reshape(-1, len(self.sim_track_fields))
                    self.validate_track_batch_event_ids(selected_tracks_bt_sim, self.sim_track_fields, f"sim batch {i}")
                    selected_tracks_sim = jax.device_put(selected_tracks_bt_sim)
                    evts_sim = self.get_batch_global_event_ids(dataloader_sim, i, selected_tracks_sim)

                    # target
                    ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id = get_target(self, i, evts_sim, target)

                    loss_val, _, _, _, _ = self.compute_loss(selected_tracks_sim, i, ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id, with_grad=False, with_loss=True, use_physical_params=True)
                    tot_loss += loss_val # type: ignore
                logger.debug(f"Total loss: {tot_loss}")
                return tot_loss
            
            def grad_wrapper(args):
                logger.debug(f"Grad wrapper called with args: {args}")
                # Update the current params with the new values
                self.current_params = self.current_params.replace(**{key: args[i] for i, key in enumerate(self.relevant_params_list)})
                self.current_params = self._apply_linked_diffusion(self.current_params)
                tot_grad = [0 for _ in range(len(self.relevant_params_list))]
                for i in range(len(dataloader_sim)):
                    # sim
                    selected_tracks_bt_sim = dataloader_sim[i].reshape(-1, len(self.sim_track_fields))
                    self.validate_track_batch_event_ids(selected_tracks_bt_sim, self.sim_track_fields, f"sim batch {i}")
                    selected_tracks_sim = jax.device_put(selected_tracks_bt_sim)
                    evts_sim = self.get_batch_global_event_ids(dataloader_sim, i, selected_tracks_sim)

                    # target
                    ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id = get_target(self, i, evts_sim, target)

                    _, grads, _, _, _ = self.compute_loss(selected_tracks_sim, i, ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id, with_loss=False, use_physical_params=True)
                    tot_grad = [getattr(grads, key) + tot_grad[i] for i, key in enumerate(self.relevant_params_list)]
                logger.debug(f"Average gradient: {[g/len(dataloader_sim) for g in tot_grad]}")
                return [g for g in tot_grad]

            self.configure_minimizer(loss_wrapper, grad_wrapper)
            result = self.minimizer.migrad()
            self.push_minuit_result(result)
        
        with open(f'fit_result/{self.test_name}/history_minuit_{self.out_label}.pkl', "wb") as f_history:
            pickle.dump(self.training_history, f_history)


class HessianCalculator(ParamFitter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not len(self.set_init_params) > 0:
            raise ValueError("Remember to set the initial parameter values for Hessian calculation!")

    def fit(self, dataloader_sim, target, **kwargs):

        self.prepare_fit()

        logger.info("Using the fitter for Hessian matrix calculation.")
        logger.warning(f"Arguments {kwargs} are ignored in this mode.")

        self.ref_params = self.current_params

        self.training_history['n_hit'] = []
        for i in range(len(dataloader_sim)):
            logger.info(f"Batch {i}/{len(target)}")

            # sim
            selected_tracks_bt_sim = dataloader_sim[i].reshape(-1, len(self.sim_track_fields))
            self.validate_track_batch_event_ids(selected_tracks_bt_sim, self.sim_track_fields, f"sim batch {i}")
            selected_tracks_sim = jax.device_put(selected_tracks_bt_sim)
            evts_sim = self.get_batch_global_event_ids(dataloader_sim, i, selected_tracks_sim)

            # target
            if not self.read_target:
                selected_tracks_bt_tgt = target[i].reshape(-1, len(self.tgt_track_fields))
                self.validate_track_batch_event_ids(selected_tracks_bt_tgt, self.tgt_track_fields, f"target batch {i}")
                this_target = jax.device_put(selected_tracks_bt_tgt)
            else:
                this_target = target
            ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id = self.get_simulated_target(this_target, i, evts_sim, regen=False)
            n_hit = np.sum(ref_hit_prob)
            self.training_history['n_hit'].append(n_hit)

            if self.current_mode == 'lut':
                loss_val, grads, aux, hess, aux_hess = self.compute_loss(selected_tracks_sim, i, ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, ref_pixel_id, with_loss=True, with_grad=True, with_hess=True)
                self.training_history['hessian'].append(format_hessian(hess))
                self.training_history['gradient'].append(format_hessian(grads))
                self.training_history['losses_iter'].append(loss_val.item())

            else:
                hess, aux = jax.jacfwd(jax.jacrev(params_loss_parametrized, (0), has_aux=True), has_aux=True)(self.fit_params, ref_adcs, ref_pixel_x, ref_pixel_y, ref_pixel_z, ref_ticks, ref_hit_prob, ref_event, selected_tracks_sim, self.sim_track_fields, rngkey=i, loss_fn=self.loss_fn, **self.loss_fn_kw)
                self.training_history['hessian'].append(format_hessian(hess))

            with open(f'fit_result/{self.test_name}/history_batch{i}_{self.out_label}.pkl', "wb") as f_history:
                pickle.dump(self.training_history, f_history)
            if os.path.exists(f'fit_result/{self.test_name}/history_batch{i-1}_{self.out_label}.pkl'):
                os.remove(f'fit_result/{self.test_name}/history_batch{i-1}_{self.out_label}.pkl')

        if os.path.exists('target_' + self.out_label):
            shutil.rmtree('target_' + self.out_label, ignore_errors=True)


class ChargeDriftDiagnostic(ParamFitter):
    """Forward-only check of target vs sim charge as a function of drift tick.

    For every batch, simulate the target hits (stochastic, at the target
    parameters) and the probabilistic sim with the fitted parameters set to
    their target values. Optionally repeat the sim with 1/lifetime shifted by
    each value in `inv_lifetime_shifts` (µs⁻¹), which calibrates how a 1/τ
    offset shows up in the ratio. Accumulates, per tick:
      target:  ΣQ, N hits, Σ pixel_z (drift coordinate of the hits)
      sim:     Σ p·Q, Σ p  (p = per-(pixel, slot, tick) hit probability),
               and Σ p·Q·α with the loss's per-track α = ΣQ_tgt / ΣQ_sim
    and, per track, ΣQ_tgt, ΣQ_sim and the charge-weighted mean tick of each.
    With LARND_CD_PIXELS=1 it also stores, per pixel and track, ΣQ and the
    charge-weighted mean tick of the target hits and of the unshifted sim
    (Σ p·Q), for the within-track comparisons (res['pixels']).
    `param_shifts` [(name, rel), ...] adds sims with one parameter scaled by
    (1 + rel) (keys "<name><rel:+g>", e.g. "Ab+0.01"), for linear-response
    (Jacobian) estimates of how a charge mismatch maps onto every fitted
    parameter. With LARND_CD_SLICE_TICKS=<W> it also stores, per track and
    per W-tick drift slice: the target ΣQ and hit count (slc_tgt, slcN_tgt),
    every variant's Σ p·Q (slc_sim_<key>), and for the first variant the
    expected hit count Σ p (slcN_sim) and the hit/no-hit variance
    Σ_slot (Σ Q²p − (Σ Qp)²) (slcV_sim), i.e. the slice-sum loss ingredients.
    No gradients; results go to fit_result/<test_name>/chargedrift_<label>.pkl.
    """

    def __init__(self, inv_lifetime_shifts=(0.0,), param_shifts=(), **kwargs):
        self.inv_lifetime_shifts = [float(s) for s in inv_lifetime_shifts]
        self.param_shifts = [(str(n), float(r)) for n, r in param_shifts]
        super().__init__(**kwargs)
        if not self.probabilistic_sim:
            raise ValueError("ChargeDriftDiagnostic needs --probabilistic_sim")

    def _eval_params(self):
        truth = {p: float(getattr(self.target_params, p)) for p in self.relevant_params_list + self.shift_no_fit}
        base = self._apply_linked_diffusion(self.current_params.replace(**truth))
        tau0 = float(getattr(base, 'lifetime'))
        out = []
        for s in self.inv_lifetime_shifts:
            tau = 1.0 / (1.0 / tau0 + s)
            out.append((s, self._apply_linked_diffusion(base.replace(lifetime=tau))))
        for name, rel in self.param_shifts:
            if name not in truth:
                raise ValueError(f"param shift {name}: not a fitted parameter ({sorted(truth)})")
            prm = self.current_params.replace(**{**truth, name: truth[name] * (1.0 + rel)})
            out.append((f"{name}{rel:+g}", self._apply_linked_diffusion(prm)))
        return tau0, out

    @staticmethod
    def _pix_append(pix, who, batch, event, px, py, Q, tick):
        """Per-pixel rows: batch, event index in the batch, pixel x/y [cm], ΣQ [ke], charge-weighted mean tick."""
        n = np.asarray(Q).size
        pix[f'{who}_batch'].append(np.full(n, batch, dtype=np.int32))
        pix[f'{who}_event'].append(np.asarray(event, dtype=np.int32))
        pix[f'{who}_px'].append(np.asarray(px, dtype=np.float32))
        pix[f'{who}_py'].append(np.asarray(py, dtype=np.float32))
        pix[f'{who}_Q'].append(np.asarray(Q, dtype=np.float32))
        pix[f'{who}_tick'].append(np.asarray(tick, dtype=np.float32))

    @staticmethod
    def _acc(store, key, arr):
        arr = np.asarray(arr, dtype=np.float64)
        old = store.get(key)
        if old is None:
            store[key] = arr.copy()
            return
        if old.shape[0] < arr.shape[0]:
            old = np.pad(old, (0, arr.shape[0] - old.shape[0]))
        elif arr.shape[0] < old.shape[0]:
            arr = np.pad(arr, (0, old.shape[0] - arr.shape[0]))
        store[key] = old + arr

    def fit(self, dataloader_sim, target, **kwargs):
        self.prepare_fit()
        tau0, variants = self._eval_params()
        logger.info(f"Charge-vs-drift diagnostic: lifetime truth {tau0:.3f} µs, 1/τ shifts {self.inv_lifetime_shifts}")
        for k in self.relevant_params_list + self.shift_no_fit + list(self.set_params):
            logger.info(f"  eval {k} = {float(getattr(variants[0][1], k))}  (target {float(getattr(self.target_params, k))})")

        CB = 50  # ticks per coarse bin for the per-batch histograms
        coarse = {'tgt_sumQ': [], 'tgt_n': []}
        for s, _ in variants:
            coarse[f'sumPQ_{s}'] = []
            coarse[f'sumP_{s}'] = []
            coarse[f'sumPQa_{s}'] = []
        hist = {'tgt': {}}
        for s, _ in variants:
            hist[s] = {}
        tracks = {'batch': [], 'event': [], 'sumQ_tgt': [], 'tick_tgt': [], 'nhit_tgt': []}
        store_pix = os.environ.get('LARND_CD_PIXELS', '0') == '1'
        pix = {f'{w}_{c}': [] for w in ('tgt', 'sim') for c in ('batch', 'event', 'px', 'py', 'Q', 'tick')}
        for s, _ in variants:
            tracks[f'sumQ_sim_{s}'] = []
            tracks[f'tick_sim_{s}'] = []
        SLT = int(os.environ.get('LARND_CD_SLICE_TICKS', '0'))         # per-track drift slices (0 = off)
        NBS = -(-4000 // SLT) if SLT > 0 else 0                          # slices cover ticks 0..3999 (later ticks -> last slice)
        if SLT > 0:
            for k in ['slc_tgt', 'slcN_tgt', 'slcN_sim', 'slcV_sim'] + [f'slc_sim_{s}' for s, _ in variants]:
                tracks[k] = []

        def _tbins(a):
            """Sum the last (tick) axis of a jnp array into NBS slices of SLT ticks."""
            nt = a.shape[-1]; L = NBS * SLT
            if nt > L:
                a = jnp.concatenate([a[..., :L - 1], jnp.sum(a[..., L - 1:], axis=-1, keepdims=True)], axis=-1)
            else:
                a = jnp.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, L - nt)])
            return jnp.sum(a.reshape(a.shape[:-1] + (NBS, SLT)), axis=-1)
        n_tr = self.loss_strategy.max_tracks_stochastic if hasattr(self.loss_strategy, 'max_tracks_stochastic') else 4096
        out = f'fit_result/{self.test_name}/chargedrift_{self.out_label}.pkl'

        for i in tqdm(range(len(dataloader_sim))):
            t0 = time()
            selected_tracks_bt_sim = dataloader_sim[i].reshape(-1, len(self.sim_track_fields))
            self.validate_track_batch_event_ids(selected_tracks_bt_sim, self.sim_track_fields, f"sim batch {i}")
            selected_tracks_sim = jax.device_put(selected_tracks_bt_sim)
            evts_sim = self.get_batch_global_event_ids(dataloader_sim, i, selected_tracks_sim)
            if not self.read_target:
                selected_tracks_bt_tgt = target[i].reshape(-1, len(self.tgt_track_fields))
                self.validate_track_batch_event_ids(selected_tracks_bt_tgt, self.tgt_track_fields, f"target batch {i}")
                this_target = jax.device_put(selected_tracks_bt_tgt)
            else:
                this_target = target
            ref_adcs, ref_px, ref_py, ref_pixel_z, ref_ticks, _, ref_event, _ = self.get_simulated_target(this_target, i, evts_sim, regen=False)

            Q_t = np.asarray(adc2charge(ref_adcs, self.target_params), dtype=np.float64)
            tk_t = np.asarray(ref_ticks).astype(np.int64)
            ev_t = np.asarray(ref_event).astype(np.int64)
            z_t = np.asarray(ref_pixel_z, dtype=np.float64)
            ok = (ev_t >= 0) & (tk_t >= 0)
            Q_t, tk_t, ev_t, z_t = Q_t[ok], tk_t[ok], ev_t[ok], z_t[ok]
            if store_pix:
                px_t = np.asarray(ref_px, dtype=np.float64)[ok]; py_t = np.asarray(ref_py, dtype=np.float64)[ok]
                key, inv = np.unique(np.stack([ev_t, np.round(px_t * 1e3).astype(np.int64), np.round(py_t * 1e3).astype(np.int64)], 1),
                                     axis=0, return_inverse=True)
                inv = inv.ravel(); qp = np.bincount(inv, weights=Q_t)
                self._pix_append(pix, 'tgt', i, key[:, 0], key[:, 1] / 1e3, key[:, 2] / 1e3, qp,
                                 np.bincount(inv, weights=Q_t * tk_t) / np.maximum(qp, 1e-12))
            self._acc(hist['tgt'], 'sumQ', np.bincount(tk_t, weights=Q_t))
            self._acc(hist['tgt'], 'n', np.bincount(tk_t).astype(np.float64))
            self._acc(hist['tgt'], 'sumZ', np.bincount(tk_t, weights=z_t))
            self._acc(hist['tgt'], 'sumQ2', np.bincount(tk_t, weights=Q_t * Q_t))
            coarse['tgt_sumQ'].append(np.bincount(tk_t // CB, weights=Q_t))
            coarse['tgt_n'].append(np.bincount(tk_t // CB).astype(np.float64))
            if ev_t.size and ev_t.max() >= n_tr:
                logger.warning(f"batch {i}: target event index {ev_t.max()} >= max_tracks_stochastic {n_tr}; per-track sums are clipped as in the loss")
                ev_t = np.minimum(ev_t, n_tr - 1)
            sumQ_tgt_tr = np.bincount(ev_t, weights=Q_t, minlength=n_tr)[:n_tr]
            sumQt_tgt_tr = np.bincount(ev_t, weights=Q_t * tk_t, minlength=n_tr)[:n_tr]
            nhit_tgt_tr = np.bincount(ev_t, minlength=n_tr)[:n_tr]
            if SLT > 0:
                sidx = ev_t * NBS + np.minimum(tk_t // SLT, NBS - 1)
                slc_tgt = np.bincount(sidx, weights=Q_t, minlength=n_tr * NBS)[:n_tr * NBS].reshape(n_tr, NBS)
                slcN_tgt = np.bincount(sidx, minlength=n_tr * NBS)[:n_tr * NBS].reshape(n_tr, NBS)
                slc_sim = {}

            sim_tr = {}
            for s, prm in variants:
                pred = self.sim_strategy.predict(prm, selected_tracks_sim, self.sim_track_fields, None)
                valid = (pred['unique_pixels'] >= 0)
                p = jnp.exp(pred['hit_prob']) * valid[:, None, None]          # (Npix, Nhits, Nticks)
                Qg = adc2charge(pred['adcs_distrib'], prm)
                pQ = p * Qg
                ev_p = jnp.clip(pred['event'].astype(jnp.int32), 0, n_tr - 1)
                pQ_pix = jnp.sum(pQ, axis=1)                                   # (Npix, Nticks)
                sumQ_sim_tr = jax.ops.segment_sum(jnp.sum(pQ_pix, axis=1), ev_p, num_segments=n_tr)
                tick_ax = jnp.arange(pQ_pix.shape[1])
                sumQt_sim_tr = jax.ops.segment_sum(jnp.sum(pQ_pix * tick_ax[None, :], axis=1), ev_p, num_segments=n_tr)
                eps = getattr(self.loss_strategy, 'per_track_scale_eps_ke', 1.0)
                lo, hi = getattr(self.loss_strategy, 'per_track_scale_clip', (0.1, 10.0))
                alpha = jnp.clip((jnp.asarray(sumQ_tgt_tr) + eps) / (sumQ_sim_tr + eps), lo, hi)
                h_pq = np.asarray(jnp.sum(pQ_pix, axis=0), dtype=np.float64)
                h_p = np.asarray(jnp.sum(p, axis=(0, 1)), dtype=np.float64)
                h_pqa = np.asarray(jnp.sum(pQ_pix * alpha[ev_p][:, None], axis=0), dtype=np.float64)
                self._acc(hist[s], 'sumPQ', h_pq)
                self._acc(hist[s], 'sumP', h_p)
                self._acc(hist[s], 'sumPQa', h_pqa)
                cb_idx = np.arange(h_pq.size) // CB
                coarse[f'sumPQ_{s}'].append(np.bincount(cb_idx, weights=h_pq))
                coarse[f'sumP_{s}'].append(np.bincount(cb_idx, weights=h_p))
                coarse[f'sumPQa_{s}'].append(np.bincount(cb_idx, weights=h_pqa))
                sim_tr[s] = (np.asarray(sumQ_sim_tr, dtype=np.float64), np.asarray(sumQt_sim_tr, dtype=np.float64))
                if SLT > 0:
                    slc_sim[s] = np.asarray(jax.ops.segment_sum(_tbins(pQ_pix), ev_p, num_segments=n_tr), dtype=np.float32)
                    if s == variants[0][0]:
                        Bq = _tbins(pQ); Aq = _tbins(p * Qg * Qg)                    # (Npix, Nhits, NBS)
                        vb = jnp.sum(jnp.maximum(Aq - Bq * Bq, 0.0), axis=1)       # (Npix, NBS)
                        slcV_sim = np.asarray(jax.ops.segment_sum(vb, ev_p, num_segments=n_tr), dtype=np.float32)
                        slcN_sim = np.asarray(jax.ops.segment_sum(_tbins(jnp.sum(p, axis=1)), ev_p, num_segments=n_tr),
                                              dtype=np.float32)
                if store_pix and s == variants[0][0]:
                    q_px = np.asarray(jnp.sum(pQ_pix, axis=1), dtype=np.float64)
                    qt_px = np.asarray(jnp.sum(pQ_pix * tick_ax[None, :], axis=1), dtype=np.float64)
                    keep = np.asarray(valid) & (q_px > 1e-3)
                    self._pix_append(pix, 'sim', i, np.asarray(ev_p)[keep], np.asarray(pred['pixel_x'], dtype=np.float64)[keep],
                                     np.asarray(pred['pixel_y'], dtype=np.float64)[keep], q_px[keep],
                                     qt_px[keep] / np.maximum(q_px[keep], 1e-12))

            live = (nhit_tgt_tr > 0) | (sim_tr[variants[0][0]][0] > 0)
            idx = np.nonzero(live)[0]
            tracks['batch'].append(np.full(idx.size, i))
            tracks['event'].append(idx)
            tracks['sumQ_tgt'].append(sumQ_tgt_tr[idx])
            tracks['tick_tgt'].append(sumQt_tgt_tr[idx] / np.maximum(sumQ_tgt_tr[idx], 1e-12))
            tracks['nhit_tgt'].append(nhit_tgt_tr[idx])
            for s, _ in variants:
                sq, sqt = sim_tr[s]
                tracks[f'sumQ_sim_{s}'].append(sq[idx])
                tracks[f'tick_sim_{s}'].append(sqt[idx] / np.maximum(sq[idx], 1e-12))
                if SLT > 0:
                    tracks[f'slc_sim_{s}'].append(slc_sim[s][idx])
            if SLT > 0:
                tracks['slc_tgt'].append(slc_tgt[idx].astype(np.float32))
                tracks['slcN_tgt'].append(slcN_tgt[idx].astype(np.float32))
                tracks['slcN_sim'].append(slcN_sim[idx])
                tracks['slcV_sim'].append(slcV_sim[idx])
            logger.info(f"batch {i}: {idx.size} tracks, {Q_t.size} target hits, {time() - t0:.2f} s")

            if (i + 1) % 25 == 0 or i == len(dataloader_sim) - 1:
                nb = max(a.size for v in coarse.values() for a in v)
                res = {'hist': hist, 'tracks': {k: np.concatenate(v) for k, v in tracks.items()},
                       'coarse': {k: np.stack([np.pad(a, (0, nb - a.size)) for a in v]) for k, v in coarse.items()},
                       'coarse_ticks': CB,
                       **({'pixels': {k: np.concatenate(v) if v else np.zeros(0) for k, v in pix.items()}} if store_pix else {}),
                       'meta': {'lifetime_truth': tau0, 'inv_lifetime_shifts': self.inv_lifetime_shifts,
                                'param_shifts': self.param_shifts, 'variant_keys': [s for s, _ in variants],
                                'slice_ticks': SLT,
                                't_sampling_us': float(self.current_params.t_sampling), 'n_batches_done': i + 1,
                                'eval_params': {k: float(getattr(variants[0][1], k)) for k in
                                                self.relevant_params_list + self.shift_no_fit + list(self.set_params)},
                                'label': self.out_label}}
                with open(out, 'wb') as f:
                    pickle.dump(res, f)
        logger.info(f"wrote {out}")
        if os.path.exists('target_' + self.out_label):
            shutil.rmtree('target_' + self.out_label, ignore_errors=True)
