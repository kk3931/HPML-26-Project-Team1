# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys


def is_ray_initialized():
    """Check an already-imported Ray runtime without importing Ray."""
    ray = sys.modules.get("ray")
    if ray is None:
        return False
    try:
        return ray.is_initialized()
    except AttributeError:
        return False


def is_in_ray_actor():
    """Check actor state only when Ray is already imported."""
    ray = sys.modules.get("ray")
    if ray is None:
        return False
    try:
        return (
            ray.is_initialized()
            and ray.get_runtime_context().get_actor_id() is not None
        )
    except AttributeError:
        return False
