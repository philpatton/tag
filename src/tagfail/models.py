"""NumPyro models for estimating survival from tag data."""

from numpyro.contrib.control_flow import scan
from numpyro.ops.indexing import Vindex
from jax.scipy.special import expit
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist


def tag_hmm(data, prior_cfg, predict=False, tag_model="exponential"):

    if tag_model not in ["gompertz", "exponential"]:
        raise ValueError("'battery_model must be 'gompertz' or 'exponential'")

    # unpack data dict
    y = jnp.array(data["y"])
    effort = jnp.array(data["effort"])
    addition = jnp.array(data["addition"])
    age = jnp.array(data["age"])
    year_idx = jnp.array(data["year"])
    year_count = data["year_count"]
    fox_count = data["fox_count"]

    # unpack prior dict
    mu_logit_gamma = prior_cfg["mu_logit_gamma"]
    sigma_logit_gamma = prior_cfg["sigma_logit_gamma"]

    mu_logit_rho = prior_cfg["mu_logit_rho"]
    sigma_logit_rho = prior_cfg["sigma_logit_rho"]

    mu_logit_theta = prior_cfg["mu_logit_theta"]
    sigma_logit_theta = prior_cfg["sigma_logit_theta"]

    mu_logit_r = prior_cfg["mu_logit_r"]
    sigma_logit_r = prior_cfg["sigma_logit_r"]

    mu_mu_phi = prior_cfg["mu_mu_phi"]
    sigma_mu_phi = prior_cfg["sigma_mu_phi"]
    sigma_sigma_phi = prior_cfg["sigma_sigma_phi"]

    # plates
    year_plate = numpyro.plate("year", year_count)
    fox_plate = numpyro.plate("fox", fox_count)

    # hyper priors for survival
    mu_phi = numpyro.sample("mu_phi", dist.Normal(mu_mu_phi, sigma_mu_phi))
    sigma_phi = numpyro.sample("sigma_phi", dist.HalfNormal(sigma_sigma_phi))

    # monthly survival for each year
    with year_plate:
        raw_phi = numpyro.sample("raw_phi", dist.Normal(0, 1))
        phi_month = numpyro.deterministic(
            "phi_month", expit(mu_phi + sigma_phi * raw_phi)
        )

    # annual survival probability
    phi = numpyro.deterministic("s", phi_month**12)

    # probability of hearing live transmission
    logit_rho = numpyro.sample("logit_rho", dist.Normal(mu_logit_rho, sigma_logit_rho))
    rho = numpyro.deterministic("rho", expit(logit_rho))

    # probability of hearing dead transmission
    logit_theta = numpyro.sample(
        "logit_theta", dist.Normal(mu_logit_theta, sigma_logit_theta)
    )
    theta = numpyro.deterministic("theta", expit(logit_theta))

    # probability of tag going silent
    logit_r = numpyro.sample("logit_r", dist.Normal(mu_logit_r, sigma_logit_r))
    r = numpyro.deterministic("r", expit(logit_r))

    if tag_model == "gompertz":
        log_eta = numpyro.sample("log_eta", dist.Normal(0, 1))
        eta = numpyro.deterministic("eta", jnp.exp(log_eta))
        log_b = numpyro.sample("log_b", dist.Normal(0, 1))
        b = numpyro.deterministic("b", jnp.exp(log_b))

    elif tag_model == "exponential":
        logit_gamma = numpyro.sample(
            "logit_gamma", dist.Normal(mu_logit_gamma, sigma_logit_gamma)
        )
        gamma = numpyro.deterministic("gamma", expit(logit_gamma))
        tag_lifespan = numpyro.deterministic("tag_lifespan", 1 / (12 * (1 - gamma)))

    # observation probability matrix
    rho_mat = jnp.array(
        [
            [1, 0, 0],  # 0 pre-tag
            [1 - rho, rho, 0],  # 1 alive, tag
            [1, 0, 0],  # 4 alive, tag failed
            [1 - theta, 0, theta],  # 2 dead, transmitting
            [1, 0, 0],  # 3 dead, silent
        ]
    )

    def transition_and_capture(carry, y_current):

        x_previous, t = carry
        year_t = year_idx[t]
        s_t = phi_month[year_t]
        addition_t = addition[t]

        if tag_model == "gompertz":
            age_t = age[t]
            gamma_t = jnp.exp(-eta * jnp.exp(b * age_t) * jnp.expm1(b))

        elif tag_model == "exponential":
            gamma_t = gamma

        tpm = build_tpm(addition_t=addition_t, gamma=gamma_t, s_t=s_t, r=r)

        with fox_plate:

            # probability of transitioning depends on the previous state
            mu_x_current = Vindex(tpm)[..., x_previous, :]

            # manually clamp probabilities
            eps = 1e-6
            mu_x_current = (mu_x_current + eps) / (1 + eps * mu_x_current.shape[-1])

            x_current = numpyro.sample(
                "x",
                dist.Categorical(probs=mu_x_current),
                infer={"enumerate": "parallel"},
            )

            # put all weight at zero for periods without sampling
            zeros = jnp.array([1, 0, 0])
            probs = jnp.where(effort[t] == 1, rho_mat[x_current], zeros)

            numpyro.sample(
                "y",
                dist.Categorical(probs=dist.util.clamp_probs(probs)),
                obs=None if predict else y_current,
            )

        return (
            x_current,
            t + 1,
        ), None

    state_init = jnp.zeros(fox_count, dtype=jnp.int32)
    scan(transition_and_capture, (state_init, 0), y)


def build_tpm(addition_t, gamma, s_t, r):
    """Return a transition prob. matrix indexed [..., from_state, to_state]."""
    args = (addition_t, gamma, s_t, r)
    batch = jnp.broadcast_shapes(*(jnp.shape(x) for x in args))
    a, g, s, r = (jnp.broadcast_to(x, batch) for x in args)
    zero = jnp.zeros(batch)
    one = jnp.ones(batch)

    rows = [
        jnp.stack([1 - a,    a,      zero,      zero,            zero], -1), # from pre-tag
        jnp.stack([ zero,  s*g, s*(1 - g), (1 - s)*g, (1 - s)*(1 - g)], -1), # from alive, working tag
        jnp.stack([ zero,  a*s, (1 - a)*s,      zero,           1 - s], -1), # from  alive, tag failed
        jnp.stack([ zero, zero,      zero,     1 - r,               r], -1), # from dead, working tag
        jnp.stack([ zero, zero,      zero,      zero,             one], -1), # from dead, broken tag
    ]
    return jnp.stack(rows, axis=-2)


def tag_binomial(data, prior_cfg):

    years = data["year"].values
    year_count = len(np.unique(years))
    year_idx = years - np.min(years)
    months = data["month"]
    total = data["total"].values
    y = data["total_survived"].values

    year_plate = numpyro.plate("year", year_count)

    mu_mu_phi = prior_cfg["mu_mu_phi"]
    sigma_mu_phi = prior_cfg["sigma_mu_phi"]

    sigma_sigma_phi = prior_cfg["sigma_sigma_phi"]

    mu_phi = numpyro.sample("mu_phi", dist.Normal(mu_mu_phi, sigma_mu_phi))
    sigma_phi = numpyro.sample("sigma_phi", dist.HalfNormal(sigma_sigma_phi))

    with year_plate:
        phi_raw = numpyro.sample("phi_raw", dist.Normal(0, 1))
        phi_month = numpyro.deterministic(
            "phi_month", expit(mu_phi + sigma_phi * phi_raw)
        )

    numpyro.sample("y", dist.Binomial(total, phi_month[year_idx]), obs=y)
    numpyro.deterministic("phi", phi_month**12)
