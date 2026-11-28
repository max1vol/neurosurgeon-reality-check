"""UR12e kinematics in the Reality Check base frame."""
from math import cos, pi, sin

import numpy as np

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
TABLE = -0.187
LOWER = np.array([-4.47, -6.0, -2.775, -6.0, -6.0, -6.0])
UPPER = np.array([-1.38, 6.0, -0.54, 6.0, 6.0, 6.0])
RX = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
LINKS = (
    ((0, 0, .1807), np.diag([-1., -1., 1.])),
    ((0, 0, 0), RX),
    ((-.6127, 0, 0), np.eye(3)),
    ((-.57155, 0, .17415), np.eye(3)),
    ((0, -.11985, 0), RX),
    ((0, .11655, 0), RX.T),
)
# Combined fixed rotations from wrist 3 through flange and tool0.
FLANGE_ROTATION = np.eye(3)
PALM_OFFSET = .1314


def z_rotation(angle):
    c, s = cos(angle), sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def frames(q):
    origins = np.empty((6, 3))
    axes = np.empty((6, 3))
    p, r = np.zeros(3), np.eye(3)
    for i, (angle, (offset, rotation)) in enumerate(zip(q, LINKS)):
        p = p + r @ offset
        r = r @ rotation
        origins[i], axes[i] = p, r[:, 2]
        r = r @ z_rotation(angle)
    flange = r @ FLANGE_ROTATION
    mount = flange @ z_rotation(7 * pi / 8)
    palm = p + flange[:, 2] * PALM_OFFSET
    rotation = mount @ z_rotation(-pi / 2)
    return origins, axes, p, mount, palm, rotation


def down(open_yaw):
    opening = np.array([cos(open_yaw), sin(open_yaw), 0.])
    approach = np.array([0., 0., -1.])
    return np.column_stack((np.cross(opening, approach), opening, approach))


def solve(q_start, palm_goal, rotation_goal):
    q = q_start.copy()
    for _ in range(65):
        origins, axes, _, _, palm, rotation = frames(q)
        displacement = palm_goal - palm
        twist = 0.5 * np.cross(rotation.T, rotation_goal.T).sum(axis=0)
        if np.linalg.norm(displacement) < .0006 and np.linalg.norm(twist) < .008:
            if np.all(origins >= [-.48, -.58, -.182]) and np.all(origins[:, :2] <= [.935, .43]):
                return q
            break
        jac = np.vstack((np.cross(axes, palm - origins).T, .32 * axes.T))
        correction = jac.T @ np.linalg.solve(
            jac @ jac.T + .00018 * np.eye(6), np.r_[displacement, .32 * twist]
        )
        q = np.clip(q + np.clip(correction, -.18, .18), LOWER, UPPER)
    return None


def safe(q):
    origins = frames(q)[0]
    return bool(
        np.all(q >= LOWER) and np.all(q <= UPPER)
        and np.all(origins >= [-.48, -.58, -.185])
        and np.all(origins[:, :2] <= [.937, .433])
    )


def step_towards(commanded, goal, speed):
    delta = goal - commanded
    peak = np.max(np.abs(delta))
    if peak > .027:
        delta *= .027 / peak
    origins, axes, flange, _, palm, _ = frames(commanded)
    velocities = np.cross(axes, flange - origins).T @ delta
    tcp = np.cross(axes, palm - origins).T @ delta
    travel = max(np.linalg.norm(velocities), np.linalg.norm(tcp))
    if travel > speed * .05:
        delta *= speed * .05 / travel
    return delta if safe(commanded + delta) else np.zeros(6)
