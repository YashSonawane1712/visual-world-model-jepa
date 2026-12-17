import inspect

from src.models.world_model import WorldModel
from src.models.dynamics_predictor import DynamicsPredictor
from src.data.dataset import PendulumWindowDataset
from src.training import engine


def test_model_forward_signature_is_visual_only():
    params = set(inspect.signature(WorldModel.forward).parameters) - {"self"}
    assert params == {"frames", "actions", "context_frames", "compute_targets"}
    banned = {"state", "theta", "theta_dot", "obs", "observation", "reward", "eval_state"}
    assert not (params & banned)
    assert set(inspect.signature(DynamicsPredictor.forward).parameters) == {"self", "z", "a"}


def test_training_batch_has_no_eval_labels(tiny_cfg):
    ds = PendulumWindowDataset(tiny_cfg, "train", 5)
    assert set(ds[0]) == {"frames", "actions"}
    src = inspect.getsource(engine)
    assert "eval_state" not in src and "theta" not in src
