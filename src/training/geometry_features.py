'''
Derive geometry_v1 terrain features from existing observation planes.
'''

import numpy as np
import torch

from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


SPATIAL_KEYS = (
    "elevation", "obstacles", "hazards", "special_traversal", "goal",
    "enemy_occupancy", "agent_occupancy", "map_mask",
)
NEIGHBORS = (("up", 0, -1), ("right", 1, 0), ("down", 0, 1), ("left", -1, 0))
GEOMETRY_FEATURE_NAMES = (
    "height",
    *(
        f"{direction}_{field}" for direction, _, _ in NEIGHBORS
        for field in ("height_delta", "obstacle", "traversal", "hazard", "boundary")
    ),
    "agent_x", "agent_y", "goal_x", "goal_y", "enemy_x", "enemy_y",
    "goal_dx", "goal_dy", "enemy_dx", "enemy_dy", "enemy_present",
    "map_width", "map_height", "hp_fraction",
)

# --- HELPER FUNCTIONS --- #

def _normalizing_maximum(space, label, *, allow_zero=False):
    maximum = np.asarray(space.high, dtype=np.float32)
    invalid = maximum < 0 if allow_zero else maximum <= 0
    if not np.isfinite(maximum).all() or np.any(invalid):
        sign = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} requires finite {sign} observation-space bounds")
    if not np.all(maximum == maximum.flat[0]):
        raise ValueError(f"{label} requires a common maximum across its channel")
    # Unit division preserves a flat zero-elevation plane; HP must be positive.
    divisor = float(maximum.flat[0]) or 1.0
    return torch.tensor([divisor], dtype=torch.float32)


def _cell_index(occupancy):
    return occupancy.flatten(start_dim=1).argmax(dim=1)


def _at_cell(plane, index):
    return plane.flatten(start_dim=1).gather(1, index[:, None]).squeeze(1)


def derive_geometry_features(observations, elevation_maximum, hp_maximum):
    '''
    Return terrain and position features in UP, RIGHT, DOWN, LEFT neighbor order.

    Heights share the declared elevation unit; positions use actual map extents.
    Outside neighbors and absent enemies use zero fields with boundary/presence flags.
    '''
    mask = observations["map_mask"].float()
    height = observations["elevation"].float() / elevation_maximum
    batch, padded_height, padded_width = mask.shape
    agent = _cell_index(observations["agent_occupancy"])
    goal = _cell_index(observations["goal"])
    enemy = _cell_index(observations["enemy_occupancy"])
    ax, ay = agent % padded_width, agent // padded_width
    gx, gy = goal % padded_width, goal // padded_width
    ex, ey = enemy % padded_width, enemy // padded_width
    current = _at_cell(height, agent)
    parts = [current]

    for _, dx, dy in NEIGHBORS:
        nx, ny = ax + dx, ay + dy
        in_tensor = (nx >= 0) & (nx < padded_width) & (ny >= 0) & (ny < padded_height)
        neighbor = ny.clamp(0, padded_height - 1) * padded_width + nx.clamp(0, padded_width - 1)
        valid = in_tensor & (_at_cell(mask, neighbor) > 0)
        valid_float = valid.float()
        parts.extend((
            (_at_cell(height, neighbor) - current) * valid_float,
            _at_cell(observations["obstacles"].float(), neighbor) * valid_float,
            _at_cell(observations["special_traversal"].float(), neighbor) * valid_float,
            _at_cell(observations["hazards"].float(), neighbor) * valid_float,
            (~valid).float(),
        ))

    width = mask.amax(dim=1).sum(dim=1)
    map_height = mask.amax(dim=2).sum(dim=1)
    x_denominator = (width - 1).clamp(min=1)
    y_denominator = (map_height - 1).clamp(min=1)
    present = (observations["enemy_occupancy"].flatten(start_dim=1).sum(dim=1) > 0).float()
    parts.extend((
        ax.float() / x_denominator, ay.float() / y_denominator,
        gx.float() / x_denominator, gy.float() / y_denominator,
        ex.float() / x_denominator * present, ey.float() / y_denominator * present,
        (gx - ax).float() / x_denominator, (gy - ay).float() / y_denominator,
        (ex - ax).float() / x_denominator * present,
        (ey - ay).float() / y_denominator * present, present,
        width / padded_width, map_height / padded_height,
        (observations["agent_hp"].float() / hp_maximum).reshape(batch),
    ))
    return torch.stack(parts, dim=1)

# --- Classes --- #

class GeometryExtractorV1(BaseFeaturesExtractor):
    '''
    Combine global spatial context, agent/goal embeddings, and terrain features.
    PPO shares this trainable extractor between actor and critic by default.
    '''

    representation_version = "geometry_v1"
    geometry_feature_names = GEOMETRY_FEATURE_NAMES

    def __init__(self, observation_space, global_context_dim=32):
        if type(global_context_dim) is not int or global_context_dim <= 0:
            raise ValueError("global_context_dim must be a positive integer")
        shape = observation_space["elevation"].shape
        if len(shape) != 2 or any(observation_space[key].shape != shape for key in SPATIAL_KEYS):
            raise ValueError("Geometry channels must have the same two-dimensional shape")
        if observation_space["agent_hp"].shape != (1,):
            raise ValueError("Geometry requires one HP value")

        super().__init__(observation_space, global_context_dim + 32 + len(GEOMETRY_FEATURE_NAMES))
        self.register_buffer(
            "elevation_maximum",
            _normalizing_maximum(observation_space["elevation"], "Elevation", allow_zero=True),
        )
        self.register_buffer("hp_maximum", _normalizing_maximum(observation_space["agent_hp"], "HP"))
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(len(SPATIAL_KEYS), 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
        )
        self.global_context = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * shape[0] * shape[1], global_context_dim), nn.ReLU(),
        )

    def geometry_features(self, observations):
        return derive_geometry_features(observations, self.elevation_maximum, self.hp_maximum)

    def forward(self, observations):
        mask = observations["map_mask"].float()
        planes = [
            observations[key].float() / self.elevation_maximum
            if key == "elevation" else observations[key].float()
            for key in SPATIAL_KEYS
        ]
        spatial = self.spatial_encoder(torch.stack(planes, dim=1) * mask[:, None])
        # Remove convolutional bias and neighbor spill from padded positions.
        spatial = spatial * mask[:, None]
        flattened = spatial.flatten(start_dim=2)
        agent = _cell_index(observations["agent_occupancy"])
        goal = _cell_index(observations["goal"])
        agent_context = flattened.gather(2, agent[:, None, None].expand(-1, 16, 1)).squeeze(2)
        goal_context = flattened.gather(2, goal[:, None, None].expand(-1, 16, 1)).squeeze(2)
        return torch.cat((
            self.global_context(spatial), agent_context, goal_context,
            self.geometry_features(observations),
        ), dim=1)
