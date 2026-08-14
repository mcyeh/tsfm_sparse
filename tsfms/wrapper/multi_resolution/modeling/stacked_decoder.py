from typing import List, Tuple

import torch
from torch import nn

from .timesfm_decoder_compat import ppd


class StackedDecoderWithMask(nn.Module):
  """Stacked decoder that supports an externally provided attention mask."""

  def __init__(
      self,
      hidden_size: int,
      intermediate_size: int,
      num_heads: int,
      num_kv_heads: int,
      head_dim: int,
      num_layers: int,
      rms_norm_eps: float = 1e-6,
  ):
    super().__init__()
    self.layers = nn.ModuleList([
        ppd.TimesFMDecoderLayer(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
        ) for _ in range(num_layers)
    ])

  def forward(
      self,
      hidden_states: torch.Tensor,
      paddings: torch.Tensor,
      kv_write_indices: torch.Tensor | None = None,
      kv_caches: List[Tuple[torch.Tensor, torch.Tensor]] | None = None,
      mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    if mask is None:
      padding_mask = ppd.convert_paddings_to_mask(paddings, hidden_states.dtype)
      atten_mask = ppd.causal_mask(hidden_states)
      mask = ppd.merge_masks(padding_mask, atten_mask)

    for i in range(len(self.layers)):
      layer = self.layers[i]
      kv_cache = kv_caches[i] if kv_caches is not None else None
      _, hidden_states = layer(
          hidden_states=hidden_states,
          mask=mask,
          paddings=paddings,
          kv_write_indices=kv_write_indices,
          kv_cache=kv_cache,
      )
    return hidden_states
