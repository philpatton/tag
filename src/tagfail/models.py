"""NumPyro models for estimating survival from tag data."""

from numpyro.contrib.control_flow import scan
from numpyro.ops.indexing import Vindex
from jax.scipy.special import expit
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

def state_space(data, predict):

    # unpack dict
    y = jnp.array(data['y'])
    effort = jnp.array(data['effort'])
    addition = jnp.array(data['addition'])
    age = jnp.array(data['age'])
    year_idx = jnp.array(data['year'])
    year_count = data['year_count']
    fox_count = data['fox_count']

    # plates
    year_plate = numpyro.plate('year', year_count)
    fox_plate = numpyro.plate('fox', fox_count)

    # hyper priors for survival
    mu_s = numpyro.sample('mu_s', dist.Normal(0, 5))
    sigma_s = numpyro.sample('sigma_s', dist.HalfNormal(2))

    # monthly survival for each year 
    with year_plate:
        raw_s = numpyro.sample('raw_s', dist.Normal(0, 1))
        s_monthly = numpyro.deterministic(
            's_monthly', expit(mu_s + sigma_s * raw_s)
        )

    # annual survival probability 
    s = numpyro.deterministic('s', s_monthly ** 12)

    # probability of hearing transmission
    logit_rho = numpyro.sample('logit_rho', dist.Normal(0, 5))
    rho = numpyro.deterministic('rho', expit(logit_rho))

    # # probability tag surviving from month to month 
    # logit_gamma = numpyro.sample('logit_gamma', dist.Normal(0, 5))
    # gamma = numpyro.deterministic('gamma', expit(logit_gamma))
    # tag_lifespan = numpyro.deterministic(
    #     'tag_lifespan', 1 / (12 * (1 - gamma))
    # )

    a0 = numpyro.sample('a0', dist.Normal(0, 5))
    a1 = numpyro.sample('a1', dist.Normal(0, 5))
    # log_sigma = numpyro.sample('log_sigma', dist.Normal(-0.5, 0.5))
    # sigma = numpyro.deterministic('sigma', jnp.exp(log_sigma))
    # a1 = numpyro.deterministic('a1', 1 / (2 * sigma**2))

    # probability of tag going silent
    logit_r = numpyro.sample('logit_r', dist.Normal(0, 5))
    r = numpyro.deterministic('r', expit(logit_r))

    # observation probability matrix
    rho_mat = jnp.array([
        [      1,   0,   0],  # 0 pre-tag
        [1 - rho, rho,   0],  # 1 alive, tag
        [1 - rho,   0, rho],  # 2 dead, transmitting
        [      1,   0,   0],  # 3 dead, silent
        [      1,   0,   0],  # 4 alive, tag failed
    ])

    def transition_and_capture(carry, y_current):

        x_previous, t = carry
        year_t = year_idx[t]
        s_t = s_monthly[year_t]
        addition_t = addition[t]
        age_t = age[t]

        # # compute the capture probability
        # lm_scr = jnp.exp(a0 - a1*age_t**2)
        # gamma = 1 - jnp.exp(-lm_scr)
        # gamma = 1 - jnp.exp(-a0 * a1 )
        # g = jnp.exp(-(age_t**2) / (2 * sigma**2))
        # gamma = 1 - jnp.exp(-a0 * g)
        gamma = expit(a0 + a1 * age_t)

        tpm = build_tpm(addition_t=addition_t, gamma=gamma, s_t=s_t, r=r)
        
        with fox_plate:

            # probability of transitioning depends on the previous state
            eps = 1e-6
            mu_x_current = Vindex(tpm)[..., x_previous, :]
            mu_x_current = (mu_x_current + eps) / (1 + eps * mu_x_current.shape[-1])
            x_current = numpyro.sample(
                "state",
                dist.Categorical(probs=mu_x_current),
                infer={"enumerate": "parallel"},
            )

            # put all weight at zero for periods without sampling
            zeros = jnp.array([1, 0, 0])
            probs = jnp.where(effort[t] == 1, rho_mat[x_current], zeros)

            numpyro.sample(
                "tag_data",
                dist.Categorical(probs=dist.util.clamp_probs(probs)),
                obs=None if predict else y_current
            )  

        return (x_current, t + 1,), None

    state_init = jnp.zeros(fox_count, dtype=jnp.int32)
    scan(
        transition_and_capture,
        (state_init, 0),
        y
    )

def build_tpm(addition_t, gamma, s_t, r):
    """Return a (..., 5, 5) TPM, indexed [..., from_state, to_state]."""
    args = (addition_t, gamma, s_t, r)
    batch = jnp.broadcast_shapes(*(jnp.shape(x) for x in args))
    a, g, s, r = (jnp.broadcast_to(x, batch) for x in args)
    zero = jnp.zeros(batch)
    one = jnp.ones(batch)

    rows = [
        jnp.stack([1 - a,    a,      zero,            zero,      zero], -1), # from pre-tag
        jnp.stack([ zero,  s*g, (1 - s)*g, (1 - s)*(1 - g), s*(1 - g)], -1), # from alive, working tag
        jnp.stack([ zero, zero,     1 - r,               r,      zero], -1), # from dead, working tag
        jnp.stack([ zero, zero,      zero,             one,      zero], -1), # from dead, broken tag
        jnp.stack([ zero,  a*s,      zero,           1 - s, (1 - a)*s], -1), # from  alive, tag failed
    ]
    return jnp.stack(rows, axis=-2)