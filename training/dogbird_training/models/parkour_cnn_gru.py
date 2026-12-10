"""2D Height-Map CNN + GRU unified parkour actor for Plan 10b (Asymmetric RMA + Multi-Teacher DAgger).

Preserves the exact 596-float height-map actor observation ABI of Dog & Bird jump policies:
  - obs[:, 0:46]    : proprioception + jump_cmd (ang_vel[3], proj_grav[3], jump_cmd[4], q_rel[12], qd[12], last_act[12])
  - obs[:, 46:321]  : height_grid (11 x 25 = 275 floats, indexing="xy")
  - obs[:, 321:596] : height_uncertainty (11 x 25 = 275 floats, indexing="xy")

ONNX Export ABI (explicit recurrent state):
  - Inputs : obs [1, 596], h_in [1, 1, 256]
  - Outputs: actions [1, 12], h_out [1, 1, 256]

Size: ~535K parameters (~2.1 MB FP32 ONNX), < 0.5 ms/step on Ryzen 5 7600 CPU.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

PROPRIO_DIM = 46
GRID_NY = 11
GRID_NX = 25
GRID_CELLS = GRID_NY * GRID_NX  # 275
OBS_DIM = PROPRIO_DIM + 2 * GRID_CELLS  # 596
GRU_HIDDEN_DIM = 256
ACTION_DIM = 12


class ParkourCnnGruActor(nn.Module):
    """Unified 2D Height-Map CNN + GRU temporal memory + MLP action head.

    Includes an auxiliary training-only RMA privileged-state head predicting
    (payload_norm, friction_norm) from the GRU hidden state so temporal memory
    explicitly encodes payload mass (0-4 kg) and surface dynamics.
    """

    def __init__(
        self,
        proprio_dim: int = PROPRIO_DIM,
        grid_ny: int = GRID_NY,
        grid_nx: int = GRID_NX,
        hidden_dim: int = GRU_HIDDEN_DIM,
        action_dim: int = ACTION_DIM,
        priv_dim: int = 2,
    ) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.grid_ny = grid_ny
        self.grid_nx = grid_nx
        self.grid_cells = grid_ny * grid_nx
        self.obs_dim = proprio_dim + 2 * self.grid_cells
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim

        # Proprioception encoder with LayerNorm (robust to velocity/payload shifts).
        self.proprio_enc = nn.Sequential(
            nn.LayerNorm(proprio_dim),
            nn.Linear(proprio_dim, 128),
            nn.ELU(),
        )

        # Compact 2D CNN over [hgrid, unc] channels (2 x 11 x 25 -> 32 x 3 x 7 = 672).
        # Handles raw unc=1.0 missing/shadowed cells cleanly via bounded clamping + LayerNorm.
        self.map_cnn = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 2, grid_ny, grid_nx)
            cnn_flat = int(self.map_cnn(dummy).numel())

        self.map_proj = nn.Sequential(
            nn.Linear(cnn_flat, 128),
            nn.LayerNorm(128),
            nn.ELU(),
        )

        self.gru = nn.GRU(input_size=256, hidden_size=hidden_dim, num_layers=1, batch_first=False)

        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ELU(),
            nn.Linear(128, action_dim),
        )

        # Training-only RMA auxiliary head (predicts [payload_kg / 4.0, friction / 1.2]).
        self.rma_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Linear(64, priv_dim),
        )

    def _encode_features(self, obs_flat: torch.Tensor) -> torch.Tensor:
        """Encode (N, 596) flat observations into (N, 256) fused proprio + 2D CNN features."""
        proprio = torch.clamp(obs_flat[:, : self.proprio_dim], -20.0, 20.0)
        hgrid = torch.clamp(
            obs_flat[:, self.proprio_dim : self.proprio_dim + self.grid_cells], 0.0, 1.0
        )
        unc = torch.clamp(
            obs_flat[:, self.proprio_dim + self.grid_cells : self.obs_dim], 0.0, 1.0
        )

        p_feat = self.proprio_enc(proprio)
        map_2d = torch.stack(
            [
                hgrid.reshape(-1, self.grid_ny, self.grid_nx),
                unc.reshape(-1, self.grid_ny, self.grid_nx),
            ],
            dim=1,
        )
        m_feat = self.map_proj(self.map_cnn(map_2d).flatten(1))
        return torch.cat([p_feat, m_feat], dim=-1)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        h_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a sequence of observations for DAgger/RMA training.

        Args:
            obs_seq: (T, B, 596) float32 tensor.
            h_in: optional (1, B, hidden_dim) initial hidden state.

        Returns:
            actions: (T, B, 12)
            h_out: (1, B, hidden_dim)
            rma_pred: (T, B, priv_dim)
        """
        t_len, batch_size, _ = obs_seq.shape
        feats = self._encode_features(obs_seq.reshape(t_len * batch_size, self.obs_dim))
        feats_seq = feats.reshape(t_len, batch_size, -1)
        if h_in is None:
            h_in = torch.zeros(1, batch_size, self.hidden_dim, device=obs_seq.device, dtype=obs_seq.dtype)
        gru_out, h_out = self.gru(feats_seq, h_in)
        actions = self.action_head(gru_out)
        rma_pred = self.rma_head(gru_out)
        return actions, h_out, rma_pred

    def step_single(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step inference matching the exported ONNX ABI.

        Args:
            obs: (B, 596) float32
            h_in: (1, B, hidden_dim) float32

        Returns:
            actions: (B, 12)
            h_out: (1, B, hidden_dim)
        """
        feats = self._encode_features(obs).unsqueeze(0)  # (1, B, 256)
        gru_out, h_out = self.gru(feats, h_in)
        actions = self.action_head(gru_out.squeeze(0))
        return actions, h_out


class _OnnxExportWrapper(nn.Module):
    def __init__(self, actor: ParkourCnnGruActor) -> None:
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor.step_single(obs, h_in)


def export_parkour_cnn_gru_onnx(
    actor: ParkourCnnGruActor,
    out_path: Path | str,
    opset_version: int = 17,
) -> Path:
    """Export ParkourCnnGruActor to a standalone ONNX file with explicit (obs, h_in) -> (actions, h_out)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    actor_cpu = actor.to("cpu").eval()
    wrapper = _OnnxExportWrapper(actor_cpu).eval()

    dummy_obs = torch.zeros(1, actor_cpu.obs_dim, dtype=torch.float32)
    dummy_h = torch.zeros(1, 1, actor_cpu.hidden_dim, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h),
        str(out),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["obs", "h_in"],
        output_names=["actions", "h_out"],
        dynamo=False,
    )
    return out
