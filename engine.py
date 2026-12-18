"""CPU adapter for INTACT-E1 / PushT. All control outputs come from JEPA.get_action."""

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import hashlib
import math
import base64
import io
from PIL import Image
from pathlib import Path
import numpy as np
import torch
from transformers import ViTConfig, ViTModel
from jepa import JEPA
from module import ARPredictor, Embedder, IntentActionActor, MLP
from stable_worldmodel.envs.pusht.env import PushT

HERE = Path(__file__).resolve().parent
WEIGHT_HASH = "9b77a106bac8f494b5d04f55864441be8ab9c96e198945b7b284d3d11df3c9bb"
# Full 2,336,736 action rows in the LeWM PushT dataset, including terminal rows.
MEAN = np.array([-0.007812564379916172, 0.006860687229453032], dtype=np.float32)
STD = np.array([0.20846744314141025, 0.20674862651912007], dtype=np.float32)
IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def load_model():
    path = HERE / "weights_epoch_1.pt"
    if not path.exists():
        from checkpoint import download
        download(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_HASH:
            raise ValueError("Invalid INTACT checkpoint (SHA-256 mismatch).")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    spec = ViTConfig(
        hidden_size=192,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=768,
        image_size=224,
        patch_size=14,
    )
    spec._attn_implementation = "sdpa"
    spec.interpolate_pos_encoding = True

    def projection():
        return MLP(192, 2048, 192, norm_fn=torch.nn.BatchNorm1d)

    model = JEPA(
        encoder=ViTModel(spec, add_pooling_layer=False, use_mask_token=False),
        predictor=ARPredictor(
            num_frames=3,
            input_dim=192,
            hidden_dim=192,
            output_dim=192,
            depth=6,
            heads=16,
            mlp_dim=2048,
            dim_head=64,
            dropout=0.1,
        ),
        action_encoder=Embedder(input_dim=10, emb_dim=192),
        projector=projection(),
        pred_proj=projection(),
        intent_actor=IntentActionActor(
            embed_dim=192, action_emb_dim=192, action_dim=10
        ),
        intent_mode="goal_displacement",
        predict_residual=False,
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert len(state) == 317
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def preprocess(images):
    b = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float()[:, None] / 255
    return (b - IMG_MEAN) / IMG_STD


@torch.inference_mode()
def decide(model, images, goals, history):
    # Nothing else (e.g. object coordinates, future actions) enters the model.
    b = len(images)
    x = (np.asarray(history, dtype=np.float32).reshape(b, 5, 2) - MEAN) / STD
    info = dict(
        pixels=preprocess(images),
        goal=preprocess(goals),
        action=torch.from_numpy(x.reshape(b, 1, 10)),
    )
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        sequence = model.get_action(info, horizon=5)
    assert tuple(sequence.shape) == (b, 5, 10) and torch.isfinite(sequence).all()
    return sequence.numpy().reshape(b, 25, 2) * STD + MEAN


def create_scene(state):
    # Explicit initialization avoids a physics step between placing and observing the bodies.
    env = PushT(resolution=224, with_target=True)
    env.variation_space.reset()
    env._setup()
    env.agent.position = tuple(state[:2])
    env.agent.velocity = tuple(state[5:7]) if len(state) == 7 else (0.0, 0.0)
    env.block.angle = float(state[4])
    env.block.position = tuple(state[2:4])
    env.space.reindex_shapes_for_body(env.block)
    env.space.reindex_shapes_for_body(env.agent)
    return env


def errors(state, goal):
    dist = float(np.linalg.norm(np.subtract(state[:4], goal[:4])))
    rot = abs(
        math.degrees(
            (float(goal[4]) - float(state[4]) + math.pi) % (2 * math.pi) - math.pi
        )
    )
    return [dist, rot]


def rgb_png(frame):
    b = io.BytesIO()
    Image.fromarray(frame).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii")


class Trial:
    def __init__(self, case):
        self.case = case
        self.goal = np.array(case["goal"][:5] + [0.0, 0.0], dtype=float)
        self.goal[4] %= 2 * np.pi
        ref = create_scene(self.goal)
        self.target = ref.render()
        ref.close()
        self.env = create_scene(case["start"])
        self.env._set_goal_state(self.goal)
        self.env._goal = self.target
        self.initial_history = np.array(
            case.get("history", np.zeros((5, 2))), dtype=np.float32
        ).reshape(5, 2)
        self.actions = []
        self.states = [self.env._get_obs().tolist()]
        self.decisions = []
        self.trace = [self.states[0]]
        # Record each 10 ms physics substep for playback without changing dynamics.
        self._physics = self.env.space.step
        self.env.space.step = self._record_step
        self.ok = False

    def _record_step(self, dt):
        self._physics(dt)
        self.trace.append(self.env._get_obs().tolist())

    def history(self):
        return np.concatenate(
            (
                self.initial_history,
                np.array(self.actions, dtype=np.float32).reshape(-1, 2),
            )
        )[-5:]

    def apply(self, seq, interval):
        self.decisions.append(dict(step=len(self.actions), plan=seq.tolist()))
        for action in seq[: min(interval, 50 - len(self.actions))]:
            obs, _, terminated, _, _ = self.env.step(action)
            self.actions.append(action.tolist())
            self.states.append(obs["state"].tolist())
            self.ok = bool(terminated)
            if self.ok:
                break

    def report(self):
        return dict(
            case=self.case,
            target_png=rgb_png(self.target),
            steps=len(self.actions),
            success=self.ok,
            errors=[errors(s, self.goal) for s in self.states],
            states=self.states,
            actions=self.actions,
            plans=self.decisions,
            trace=self.trace,
        )

    def close(self):
        self.env.space.step = self._physics
        self.env.close()


def run(model, cases, interval=5):
    assert interval in [1, 5, 10, 25]
    trials = [Trial(c) for c in cases]
    try:
        while True:
            alive = [t for t in trials if not t.ok and len(t.actions) < 50]
            if not alive:
                break
            images = [t.env.render() for t in alive]
            seqs = decide(
                model, images, [t.target for t in alive], [t.history() for t in alive]
            )
            for t, seq, img in zip(alive, seqs, images):
                t.apply(seq, interval)
                t.decisions[-1]["input_png"] = rgb_png(img)
        return [dict(interval=interval, **t.report()) for t in trials]
    finally:
        for t in trials:
            t.close()
