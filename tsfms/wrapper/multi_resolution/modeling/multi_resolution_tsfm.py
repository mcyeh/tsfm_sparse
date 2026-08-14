# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from os import path
from typing import Any, List, Sequence, Union, Tuple, Optional
from typing_extensions import override

import numpy as np

import torch

from huggingface_hub import snapshot_download

from ..timesfm_legacy import TimesFmHparams, TimesFmCheckpoint, TimesFmTorch
from ..timesfm_legacy import strip_leading_nans, linear_interpolation

try:
  from .checkpoint_utils import load_torch_checkpoint
except ImportError:
  from checkpoint_utils import load_torch_checkpoint
from .patched_decoder_multi_resolution import MultiResolutionTsfmConfig, PatchedTSMultiResolutionDecoder
from .constants import Constants


class MultiResolutionTsfm(TimesFmTorch):
  """Multi-resolution TSFM forecast API."""

  @override
  def __init__(
    self,
    hparams: TimesFmHparams,
    checkpoint: TimesFmCheckpoint,
    *,
    use_resolution_embeddings: bool = True,
    use_special_token: bool = True,
    use_multi_task: bool = False,
    horizon_len_coarse: int = 128,
    agg_factor: int = Constants.AGG_FACTOR.value,
    override_checkpoint_params: bool = False,
    enable_movable_special_token: bool = True,
    use_sinusoidal_positional_embeddings: bool = False,
    use_rotary_positional_embeddings: bool = True,
    use_resolution_aware_positional_embeddings: bool = False,
    use_truly_dynamic_positional_embeddings: bool = False,
    use_bidirectional_coarse_attn: bool = True,
    use_separate_special_token_resolution_embeddings: bool = True,
    use_freq_embeddings: bool = True,
  ) -> None:
    self.use_resolution_embeddings = use_resolution_embeddings
    self.use_special_token = use_special_token
    self.use_multi_task = use_multi_task
    self.override_checkpoint_params = override_checkpoint_params

    self.enable_movable_special_token = enable_movable_special_token
  
    self.use_sinusoidal_positional_embeddings = use_sinusoidal_positional_embeddings
    self.use_rotary_positional_embeddings = use_rotary_positional_embeddings
    self.use_resolution_aware_positional_embeddings = use_resolution_aware_positional_embeddings
    self.use_truly_dynamic_positional_embeddings = use_truly_dynamic_positional_embeddings

    # Attention
    self.use_bidirectional_coarse_attn = use_bidirectional_coarse_attn

    # Separate Special Token Resolution Embeddings
    self.use_separate_special_token_resolution_embeddings = use_separate_special_token_resolution_embeddings

    # Frequency Embeddings
    self.use_freq_embeddings = use_freq_embeddings

    if horizon_len_coarse <= 0:
      raise ValueError("horizon_len_coarse must be positive")
    
    if agg_factor <= 0:
      raise ValueError("agg_factor must be positive")

    self.horizon_len_coarse = horizon_len_coarse
    self.agg_factor = agg_factor

    if self.agg_factor != Constants.AGG_FACTOR.value:
      logging.warning(
          "agg_factor=%d differs from the value used during training (%d). The model is calibrated for %d-to-1 aggregation; other values are unsupported and may yield unreliable forecasts.",
          self.agg_factor,
          Constants.AGG_FACTOR.value,
          Constants.AGG_FACTOR.value,
      )
    
    super().__init__(hparams, checkpoint)


  @override
  def __post_init__(self):
    # Building MR config
    self._model_config = MultiResolutionTsfmConfig(
      num_layers=self.num_layers,
      num_heads=self.num_heads,
      hidden_size=self.model_dims,
      intermediate_size=self.model_dims,
      patch_len=self.input_patch_len,
      horizon_len=self.output_patch_len,
      head_dim=self.model_dims // self.num_heads,
      quantiles=self.quantiles,
      use_positional_embedding=self.use_pos_emb,
      use_resolution_embeddings=self.use_resolution_embeddings,
      use_special_token=self.use_special_token,
      use_multi_task=self.use_multi_task,
      horizon_len_coarse=self.horizon_len_coarse,
      agg_factor=self.agg_factor,
      enable_movable_special_token=self.enable_movable_special_token,
      use_sinusoidal_positional_embeddings=self.use_sinusoidal_positional_embeddings,
      use_rotary_positional_embeddings=self.use_rotary_positional_embeddings,
      use_resolution_aware_positional_embeddings=self.use_resolution_aware_positional_embeddings,
      use_truly_dynamic_positional_embeddings=self.use_truly_dynamic_positional_embeddings,
      use_bidirectional_coarse_attn=self.use_bidirectional_coarse_attn,
      use_separate_special_token_resolution_embeddings=self.use_separate_special_token_resolution_embeddings,
      use_freq_embeddings=self.use_freq_embeddings,
    )
    self._model = None
    self.num_cores = 1
    self.global_batch_size = self.per_core_batch_size
    self._device = torch.device("cuda:0" if (torch.cuda.is_available() and self.backend == "gpu") else "cpu")
    self._median_index = -1


  @override
  def load_from_checkpoint(
    self,
    checkpoint: TimesFmCheckpoint,
  ) -> None:
    """Loads a Multiresolution Model checkpoint from path and prepares the MR decoder for inference.
    Args:
      checkpoint: TimesFmCheckpoint object containing checkpoint info (local or HF repo).
    """

    checkpoint_path = checkpoint.path
    repo_id = checkpoint.huggingface_repo_id
    
    if checkpoint_path is None:
      checkpoint_path = path.join(
        snapshot_download(repo_id, local_dir=checkpoint.local_dir),
        Constants.CHECKPOINT_NAME.value
      )
    
    loaded_checkpoint = load_torch_checkpoint(checkpoint_path, map_location="cpu")

    requested_config_dict = dict(self._model_config.__dict__)

    if "config" in loaded_checkpoint:
      checkpoint_config_dict = loaded_checkpoint["config"]
      
      for cfg_param in checkpoint_config_dict:
        if cfg_param in requested_config_dict:
          ckpt_cfg_param = checkpoint_config_dict[cfg_param]
          req_cfg_param = requested_config_dict[cfg_param]

          if cfg_param == "quantiles":
            ckpt_cfg_param = list(ckpt_cfg_param)
            req_cfg_param = list(req_cfg_param)

          if ckpt_cfg_param != req_cfg_param:
            if not self.override_checkpoint_params:
              setattr(self._model_config, cfg_param, checkpoint_config_dict[cfg_param])
              
              logging.warning(
                f"Warning: Requested config parameter '{cfg_param}' is '{requested_config_dict[cfg_param]}' but found '{checkpoint_config_dict[cfg_param]}' from checkpoint. So, overriding to use checkpoint value. \nIf you want to use custom config parameters, please use the `override_checkpoint_params` flag during model initialization.\n"
              )
            else:
              logging.warning(
                f"Using custom config parameter '{cfg_param}' with value '{requested_config_dict[cfg_param]}' as requested and overriding checkpoint value from '{checkpoint_config_dict[cfg_param]}'. If the model was not trained with these parameters, model loading will fail."
              )
    
    if "model" in loaded_checkpoint:
      loaded_checkpoint = loaded_checkpoint["model"]

    self._model = PatchedTSMultiResolutionDecoder(self._model_config)

    logging.info("Loading checkpoint from %s", checkpoint_path)
    incompatible = self._model.load_state_dict(loaded_checkpoint, strict=True)

    if getattr(incompatible, "missing_keys", None) or getattr(incompatible, "unexpected_keys", None):
      logging.info(
        "MR decoder state load differences. missing=%s unexpected=%s",
        getattr(incompatible, "missing_keys", []),
        getattr(incompatible, "unexpected_keys", []),
      )

    logging.info(f"Loaded model from checkpoint: {checkpoint_path}")
    logging.info("Sending checkpoint to device %s", f"{self._device}")

    self._model.to(self._device)
    self._model.eval()
  

  @staticmethod
  def _preprocess_series(series: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """Apply the non-finite cleanup and gap filling.
    Args:
      series: 1D array-like of fine-resolution time series data.
    Returns:
      1D numpy array with non-finite values replaced and gaps filled via linear interpolation.
    """
    series = np.asarray(series, dtype=np.float32).reshape(-1)
    series = MultiResolutionTsfm._replace_non_finite(series)
    series = np.asarray(strip_leading_nans(series), dtype=np.float32).reshape(-1)
    
    if series.size == 0:
      return series
    
    series = np.asarray(linear_interpolation(series), dtype=np.float32).reshape(-1)
    return series


  @staticmethod
  def _slice_fine_context_from_preprocessed(
    series: np.ndarray,
    fine_len: int = Constants.CONTEXT_LEN_FINE.value,
  ) -> np.ndarray:
    """Return the rightmost fine_len points from a preprocessed series (non-finite values already handled and gaps filled)."""
    return series[-fine_len:]


  @staticmethod
  def _build_coarse_context_from_preprocessed(
    series: np.ndarray,
    agg_factor: int = Constants.AGG_FACTOR.value,
    max_coarse_ctx: int = Constants.CONTEXT_LEN_COARSE.value,
  ) -> np.ndarray:
    """Aggregate a preprocessed fine series into coarse blocks."""
    needed_raw = max_coarse_ctx * agg_factor
    raw_slice = series[-needed_raw:]

    # Ensure we only form full blocks; drop partial leading block if length not multiple.
    remainder = raw_slice.shape[0] % agg_factor
    if remainder:
      raw_slice = raw_slice[remainder:]  # align to block boundary at the right edge

    if raw_slice.shape[0] == 0:
      return np.empty((0,), dtype=np.float32)

    coarse = raw_slice.reshape(-1, agg_factor).mean(axis=1, dtype=np.float32)
    if coarse.shape[0] > max_coarse_ctx:
      coarse = coarse[-max_coarse_ctx:]
    return coarse.astype(np.float32, copy=False)


  @staticmethod
  def slice_fine_context(
    series: Union[np.ndarray, Sequence[float]], 
    fine_len: int = Constants.CONTEXT_LEN_FINE.value
  ) -> np.ndarray:
    """Return the rightmost gap-filled fine_len points (or entire series if shorter).

    Args:
      series: fine-resolution (e.g minute-level) time series data.
      fine_len: desired length of fine-level context to extract.

    Returns:
      1D array representing the fine-level context of length <= fine_len.
    """
    series = MultiResolutionTsfm._preprocess_series(series)
    return MultiResolutionTsfm._slice_fine_context_from_preprocessed(series, fine_len=fine_len)
  
  
  @staticmethod
  def build_coarse_context(
    series: np.ndarray, 
    agg_factor: int = Constants.AGG_FACTOR.value, 
    max_coarse_ctx: int = Constants.CONTEXT_LEN_COARSE.value
  ) -> np.ndarray:
    """Construct a gap-filled coarse context by:
    1. Cleaning non-finite values and interpolating gaps on the full fine series.
    2. Taking up to rightmost (max_coarse_ctx * block) raw fine samples.
    3. Partitioning into consecutive non-overlapping blocks of 'block' size from left to right (chronological order preserved).
    4. Computing the mean of each block.
    
    Args:
      series: array of fine-resolution (e.g minute-level) time series data.
      agg_factor: aggregation factor to form coarse blocks.
      max_coarse_ctx: maximum number of coarse points to return.
    
    Returns:
      1D array representing coarse context with length <= max_coarse_ctx.
    """
    series = MultiResolutionTsfm._preprocess_series(series)
    return MultiResolutionTsfm._build_coarse_context_from_preprocessed(
      series,
      agg_factor=agg_factor,
      max_coarse_ctx=max_coarse_ctx,
    )


  @staticmethod
  def build_multi_resolution(series: np.ndarray, agg_factor: int=Constants.AGG_FACTOR.value) -> Tuple[np.ndarray, np.ndarray]:
    """Builds gap-filled multi-resolution contexts from a fine-resolution time series.
    Args:
      series: array of fine-resolution (e.g minute-level) time series data.
      agg_factor: aggregation factor to form coarse blocks.
    Returns:
      Tuple of:
      - coarse_ctx: 1D array representing the coarse context.
      - fine_ctx: 1D array representing the fine context.
    """
    series = MultiResolutionTsfm._preprocess_series(series)
    coarse_ctx = MultiResolutionTsfm._build_coarse_context_from_preprocessed(
      series,
      agg_factor=agg_factor,
      max_coarse_ctx=Constants.CONTEXT_LEN_COARSE.value,
    )
    fine_ctx = MultiResolutionTsfm._slice_fine_context_from_preprocessed(
      series,
      fine_len=Constants.CONTEXT_LEN_FINE.value,
    )
    return coarse_ctx, fine_ctx
  

  @staticmethod
  def _normalize_inputs(inputs: Sequence[Any]) -> List[dict[str, Any]]:
    """Normalizes input series into a list of (possibly multi-resolution) series.

    Args:
      inputs: single series or list/tuple of series. Each series can be:
        - single-resolution: list-like or array-like of fine-resolution data.
        - multi-resolution: tuple/list of two elements (coarse_series, fine_series)

    Returns:
      List of dictionaries, each with keys:
        - "multi_res": bool indicating if multi-resolution.
        - "coarse": 1D float32 numpy array (if multi_res is True).
        - "fine": 1D float32 numpy array.
    """

    def _to_numpy_1d(x: Any) -> np.ndarray:
      if isinstance(x, np.ndarray):
        return np.asarray(x, dtype=np.float32).reshape(-1)
      if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float32).reshape(-1).numpy()
      if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32).reshape(-1)
      return np.asarray([x], dtype=np.float32)

    if isinstance(inputs, (np.ndarray, torch.Tensor)):
      return [{"multi_res": False, "fine": _to_numpy_1d(inputs)}]

    if not isinstance(inputs, (list, tuple)):
      return [{"multi_res": False, "fine": _to_numpy_1d(inputs)}]

    if inputs and all(not isinstance(x, (list, tuple, np.ndarray, torch.Tensor)) for x in inputs):
      return [{"multi_res": False, "fine": _to_numpy_1d(inputs)}]

    normalized_series = []
    for elem in inputs:
      if (
        isinstance(elem, (list, tuple))
        and len(elem) == 2
        and all(isinstance(sub, (list, tuple, np.ndarray, torch.Tensor)) for sub in elem)
      ):
        normalized_series.append(
          {"multi_res": True, "coarse": _to_numpy_1d(elem[0]), "fine": _to_numpy_1d(elem[1])}
        )
      else:
        normalized_series.append({"multi_res": False, "fine": _to_numpy_1d(elem)})

    return normalized_series
  

  @staticmethod
  def _replace_non_finite(arr: np.ndarray) -> np.ndarray:
    """Replaces non-finite values (inf, -inf) in the array with NaN.
    Args:
      arr: input numpy array.
    Returns:
      numpy array with non-finite values replaced by NaN.
    """
    if arr.size == 0:
      return arr
    if np.isfinite(arr).all():
      return arr
    arr = arr.copy()
    arr[~np.isfinite(arr)] = np.nan
    
    return arr

  
  @override
  def forecast(self, 
               inputs: Sequence[Any],
               horizon_len: Optional[int] = None, 
               batch_size: int = 8,
               *,
               restrict_quantiles: bool = False,
               quantile_forecast_len: int = 128) -> List[dict[str, Any]]:
    """Forecasts from a single fine-resolution stream.

    Derives the coarse-resolution stream by aggregating the fine-resolution
    context in blocks of `self.agg_factor` (e.g., 60 minutes -> hourly) and then runs multi-resolution decoding.

    Args:
      inputs: single series or list/tuple of multiple series. Each series can be:
        - single-resolution: list-like or array-like of fine-resolution data.
        - multi-resolution: tuple/list of two elements (coarse_series, fine_series)
          - coarse_series: list-like or array-like of coarse-resolution data.
          - fine_series: list-like or array-like of fine-resolution data.
          - If single-resolution, the coarse series will be derived by aggregating
            the fine series in blocks of `self.agg_factor`.
          - If multi-resolution, the provided coarse series will be used directly.
      horizon_len: forecast horizon length; if None, uses the model's configured horizon length.
      batch_size: batch size for forecasting.
      restrict_quantiles: if True, returns `None` for quantile forecasts beyond `quantile_forecast_len`.
      quantile_forecast_len: number of fine-resolution steps for which quantiles are returned when `restrict_quantiles` is True and steps beyond this are returned as `None`.

    Returns:
      List of dictionaries containing mean and quantile forecasts for each series input.
    """
    if self._model is None:
      raise ValueError("Checkpoint is not properly loaded.")
    
    if horizon_len is None:
      horizon_len = self.output_patch_len

    if horizon_len <= 0:
      raise ValueError("horizon_len must be positive")

    if batch_size <= 0:
      raise ValueError("batch_size must be positive")

    if restrict_quantiles and quantile_forecast_len <= 0:
      raise ValueError("quantile_forecast_len must be positive when restrict_quantiles is True")

    inputs = self._normalize_inputs(inputs)

    N = len(inputs)
    if N == 0:
      return []

    ctx_len_coarse = Constants.CONTEXT_LEN_COARSE.value
    ctx_len_fine = Constants.CONTEXT_LEN_FINE.value

    coarse_ctx_padded = np.zeros((N, ctx_len_coarse), dtype=np.float32)
    coarse_pad_mask = np.zeros((N, ctx_len_coarse), dtype=np.float32)
    fine_ctx_padded = np.zeros((N, ctx_len_fine), dtype=np.float32)
    fine_pad_mask = np.zeros((N, ctx_len_fine), dtype=np.float32)

    for i, item in enumerate(inputs):
      if item["multi_res"]:
        coarse_series = self._preprocess_series(item["coarse"])
        fine_series = self._preprocess_series(item["fine"])

        coarse_ctx_1d = coarse_series
        fine_ctx_1d = fine_series
      else:
        coarse_ctx_1d, fine_ctx_1d = self.build_multi_resolution(item["fine"], self.agg_factor)

      Lc = coarse_ctx_1d.shape[0]
      if Lc >= ctx_len_coarse:
        coarse_ctx_padded[i, :] = coarse_ctx_1d[-ctx_len_coarse:]
      else:
        pad_len = ctx_len_coarse - Lc
        if Lc:
          coarse_ctx_padded[i, pad_len:] = coarse_ctx_1d
        coarse_pad_mask[i, :pad_len] = 1.0

      Lf = fine_ctx_1d.shape[0]
      if Lf >= ctx_len_fine:
        fine_ctx_padded[i, :] = fine_ctx_1d[-ctx_len_fine:]
      else:
        pad_len = ctx_len_fine - Lf
        if Lf:
          fine_ctx_padded[i, pad_len:] = fine_ctx_1d
        fine_pad_mask[i, :pad_len] = 1.0

    # Batch normalize on CPU (vectorized torch ops) to avoid per-series overhead.
    coarse_ctx_t = torch.from_numpy(coarse_ctx_padded)
    coarse_pad_t = torch.from_numpy(coarse_pad_mask)
    fine_ctx_t = torch.from_numpy(fine_ctx_padded)
    fine_pad_t = torch.from_numpy(fine_pad_mask)

    norm_coarse, offset_coarse, scale_coarse = PatchedTSMultiResolutionDecoder._normalize_with_pad(coarse_ctx_t, pad_mask=coarse_pad_t)
    norm_fine, offset_fine, scale_fine = PatchedTSMultiResolutionDecoder._normalize_with_pad(fine_ctx_t, pad_mask=fine_pad_t)

    offsets_fine = offset_fine.squeeze(1)
    scales_fine = scale_fine.squeeze(1)
    offsets_coarse = offset_coarse.squeeze(1)
    scales_coarse = scale_coarse.squeeze(1)

    final_predictions = []

    for start in range(0, N, batch_size):
      end = min(start + batch_size, N)

      batch_coarse = norm_coarse[start:end].unsqueeze(-1).to(self._device)
      batch_coarse_pad = coarse_pad_t[start:end].unsqueeze(-1).to(self._device)
      batch_fine = norm_fine[start:end].unsqueeze(-1).to(self._device)
      batch_fine_pad = fine_pad_t[start:end].unsqueeze(-1).to(self._device)

      freq_tensor = torch.zeros((end - start, 1), dtype=torch.long, device=self._device)

      with torch.no_grad():
        preds = self._model.decode(input_ts=[batch_coarse, batch_fine],
                                   paddings=[batch_coarse_pad.float(), batch_fine_pad.float()],
                                   freq=freq_tensor, 
                                   horizon_len=horizon_len, 
                                   offsets_fine=offsets_fine[start:end],
                                   scales_fine=scales_fine[start:end],
                                   output_patch_len=self.output_patch_len,
                                   restrict_quantiles=restrict_quantiles,
                                   quantile_forecast_len=quantile_forecast_len, 
                                   offsets_coarse=offsets_coarse[start:end],
                                   scales_coarse=scales_coarse[start:end])

      final_predictions.extend(preds)

    return final_predictions
