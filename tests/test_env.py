import numpy as np

from src.env.pendulum_env import PendulumVisualEnv, angle_diff, pendulum_next_state


def test_render_and_action_smoke():
    env = PendulumVisualEnv(64)
    f = env.reset(0)
    assert f.shape == (64, 64, 3) and f.dtype == np.uint8
    a = np.array([1.5], dtype=np.float32)
    assert a.shape == (1,) and -2 <= a.item() <= 2
    f2, r, term, trunc = env.step(a)
    assert f2.shape == (64, 64, 3) and not np.array_equal(f, f2)
    env.close()


def test_action_alignment_matches_physics():
    """state_(t+1) must follow from (state_t, a_t); the off-by-one action must fit worse."""
    env = PendulumVisualEnv(64)
    env.reset(3)
    rng = np.random.default_rng(0)
    st, acts = [env.eval_state()], []
    for _ in range(20):
        a = rng.uniform(-2, 2, 1).astype(np.float32)
        env.step(a); st.append(env.eval_state()); acts.append(a[0])
    env.close()
    st, acts = np.array(st), np.array(acts)
    n_th, n_thd = pendulum_next_state(st[:-1, 0], st[:-1, 1], acts)
    good = angle_diff(n_th, st[1:, 0]).mean() + np.abs(n_thd - st[1:, 1]).mean()
    w_th, w_thd = pendulum_next_state(st[:-2, 0], st[:-2, 1], acts[1:])
    bad = angle_diff(w_th, st[1:-1, 0]).mean() + np.abs(w_thd - st[1:-1, 1]).mean()
    assert good < 1e-4 < bad
