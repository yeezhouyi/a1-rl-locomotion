"""Flax Linen network architectures for all 4 Phase-1 baselines + V2.1 terrain decoder + .npz serialization."""
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple
import flax.linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jp
import numpy as np


class RunningStats(NamedTuple):
    mean: jp.ndarray
    var: jp.ndarray
    count: jp.ndarray


def init_running_stats(dim: int) -> RunningStats:
    return RunningStats(
        mean=jp.zeros((dim,), dtype=jp.float32),
        var=jp.ones((dim,), dtype=jp.float32),
        count=jp.float32(1e-4),
    )


def update_running_stats(stats: RunningStats, x: jp.ndarray) -> RunningStats:
    flat = x.reshape(-1, x.shape[-1])
    batch_mean = jp.mean(flat, axis=0)
    batch_var = jp.var(flat, axis=0)
    batch_count = jp.float32(flat.shape[0])

    delta = batch_mean - stats.mean
    tot_count = stats.count + batch_count
    new_mean = stats.mean + delta * batch_count / tot_count
    m_a = stats.var * stats.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + jp.square(delta) * stats.count * batch_count / tot_count
    new_var = jp.maximum(m2 / tot_count, 1e-6)
    return RunningStats(mean=new_mean, var=new_var, count=tot_count)


def normalize_obs(x: jp.ndarray, stats: RunningStats, clip: float = 10.0) -> jp.ndarray:
    return jp.clip((x - stats.mean) / jp.sqrt(stats.var + 1e-6), -clip, clip)


def ortho_init(scale: float = np.sqrt(2.0)):
    return nn.initializers.orthogonal(scale=scale)


class MLP(nn.Module):
    features: Tuple[int, ...]
    out_dim: int
    out_scale: float = 0.01

    @nn.compact
    def __call__(self, x: jp.ndarray) -> jp.ndarray:
        for h in self.features:
            x = nn.Dense(h, kernel_init=ortho_init(np.sqrt(2.0)))(x)
            x = nn.elu(x)
        return nn.Dense(self.out_dim, kernel_init=ortho_init(self.out_scale))(x)


class GaussianActorCritic(nn.Module):
    algo: str
    action_dim: int = 12
    latent_dim: int = 16
    obs_dim: int = 45
    terrain_decoder: bool = False
    scan_dim: int = 45

    @nn.compact
    def __call__(
        self,
        obs: jp.ndarray,
        obs_hist_flat: jp.ndarray,
        priv_obs: jp.ndarray,
        rng: jp.ndarray,
        stop_est_grad: bool = False,
        deterministic: bool = False,
        vae_eps: Optional[jp.ndarray] = None,
    ) -> Dict[str, jp.ndarray]:
        critic = MLP((512, 256, 128), out_dim=1, out_scale=1.0, name="critic")
        value = critic(priv_obs).squeeze(-1)

        aux: Dict[str, jp.ndarray] = {}

        if self.algo == "dr_ppo":
            actor_in = obs
        elif self.algo == "oracle":
            actor_in = priv_obs
        elif self.algo == "rma_teacher":
            priv_extra = priv_obs[..., self.obs_dim:]
            z_gt = MLP((128, 64), out_dim=self.latent_dim, out_scale=0.5, name="env_encoder")(priv_extra)
            aux["z_gt"] = z_gt
            actor_in = jp.concatenate([obs, z_gt], axis=-1)
        elif self.algo == "asym_est":
            h = nn.elu(nn.Dense(256, kernel_init=ortho_init(), name="enc_fc0")(obs_hist_flat))
            h = nn.elu(nn.Dense(128, kernel_init=ortho_init(), name="enc_fc1")(h))
            v_hat = nn.Dense(3, kernel_init=ortho_init(0.5), name="enc_vel")(h)
            z_mu = nn.Dense(self.latent_dim, kernel_init=ortho_init(0.5), name="enc_z_mu")(h)
            z_logvar = jp.clip(
                nn.Dense(self.latent_dim, kernel_init=ortho_init(0.1), name="enc_z_logvar")(h),
                -6.0,
                2.0,
            )
            eps = jax.random.normal(rng, z_mu.shape) if vae_eps is None else vae_eps
            z = z_mu if deterministic else (z_mu + jp.exp(0.5 * z_logvar) * eps)

            dec_in = jp.concatenate([v_hat, z], axis=-1)
            o_next_hat = MLP((128, 64), out_dim=self.obs_dim, out_scale=0.5, name="decoder")(dec_in)

            if self.terrain_decoder:
                # Training-only DreamWaQ auxiliary terrain decoder: forces z to encode
                # 4-foot contact rhythm and local terrain elevation without adding any
                # extra weights or latency to the exported ONNX encoder/actor.
                t_h = nn.elu(nn.Dense(128, kernel_init=ortho_init(), name="dec_terrain_fc0")(dec_in))
                t_h = nn.elu(nn.Dense(64, kernel_init=ortho_init(), name="dec_terrain_fc1")(t_h))
                contact_logits = nn.Dense(4, kernel_init=ortho_init(0.5), name="dec_contact")(t_h)
                h_scan_hat = nn.Dense(self.scan_dim, kernel_init=ortho_init(0.5), name="dec_hscan")(t_h)
                aux.update(contact_logits=contact_logits, h_scan_hat=h_scan_hat)

            est_feat = jp.concatenate([v_hat, z], axis=-1)
            if stop_est_grad:
                est_feat = jax.lax.stop_gradient(est_feat)

            actor_in = jp.concatenate([obs, est_feat], axis=-1)
            aux.update(v_hat=v_hat, z_mu=z_mu, z_logvar=z_logvar, o_next_hat=o_next_hat)
        else:
            raise ValueError(f"Unsupported algo: {self.algo}")

        mean = MLP((256, 128, 64), out_dim=self.action_dim, out_scale=0.01, name="actor")(actor_in)
        log_std = self.param("log_std", nn.initializers.constant(-0.5), (self.action_dim,))
        # Cap log_std at -0.5 (sigma <= 0.61, entropy <= 11.0) to prevent upward entropy drift
        log_std = jp.clip(log_std, -4.0, -0.5)

        aux.update(mean=mean, log_std=log_std, value=value)
        return aux


class RMAStudentAdapter(nn.Module):
    latent_dim: int = 16

    @nn.compact
    def __call__(self, obs_hist_flat: jp.ndarray) -> jp.ndarray:
        return MLP((256, 128), out_dim=self.latent_dim, out_scale=0.5, name="adapter")(obs_hist_flat)


def gaussian_log_prob(action: jp.ndarray, mean: jp.ndarray, log_std: jp.ndarray) -> jp.ndarray:
    std = jp.exp(log_std)
    var = jp.square(std)
    return -0.5 * jp.sum(
        jp.square(action - mean) / var + 2.0 * log_std + jp.log(2.0 * jp.pi),
        axis=-1,
    )


def gaussian_entropy(log_std: jp.ndarray) -> jp.ndarray:
    return jp.sum(log_std + 0.5 * (1.0 + jp.log(2.0 * jp.pi)), axis=-1)


def save_checkpoint_npz(
    path: Path,
    params: Dict[str, Any],
    obs_stats: RunningStats,
    priv_stats: RunningStats,
    extra_arrays: Dict[str, Any] | None = None,
) -> Path:
    flat = flatten_dict(params, sep="/")
    payload = {f"params/{k}": np.asarray(v) for k, v in flat.items()}
    payload["obs_stats/mean"] = np.asarray(obs_stats.mean)
    payload["obs_stats/var"] = np.asarray(obs_stats.var)
    payload["obs_stats/count"] = np.asarray(obs_stats.count)
    payload["priv_stats/mean"] = np.asarray(priv_stats.mean)
    payload["priv_stats/var"] = np.asarray(priv_stats.var)
    payload["priv_stats/count"] = np.asarray(priv_stats.count)
    if extra_arrays:
        for k, v in extra_arrays.items():
            payload[k] = np.asarray(v)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    return path


def load_checkpoint_npz(path: Path) -> Tuple[Dict[str, Any], RunningStats, RunningStats]:
    raw = np.load(path, allow_pickle=False)
    flat_params = {}
    for k in raw.files:
        if k.startswith("params/"):
            flat_params[k[len("params/"):]] = jp.asarray(raw[k])
    params = unflatten_dict(flat_params, sep="/")
    obs_stats = RunningStats(
        mean=jp.asarray(raw["obs_stats/mean"]),
        var=jp.asarray(raw["obs_stats/var"]),
        count=jp.asarray(raw["obs_stats/count"]),
    )
    priv_stats = RunningStats(
        mean=jp.asarray(raw["priv_stats/mean"]),
        var=jp.asarray(raw["priv_stats/var"]),
        count=jp.asarray(raw["priv_stats/count"]),
    )
    return params, obs_stats, priv_stats
