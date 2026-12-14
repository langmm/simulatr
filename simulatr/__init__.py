r"""Top-level simulatr package API.

Provides helpers for discovering registered simulators and creating/running
simulator engines and environments.
"""

import logging
import contextlib
from typing import Optional, List, Any
logger = logging.getLogger(__name__)
from .base import _ModelEnvMeta  # noqa: E402
from .apsimx import ApsimXFile, ApsimXEngine, ApsimXEnv  # noqa: E402
from .dssat import DSSATWeatherFile, DSSATSoilFile  # noqa: F401, E402
from ._version import __version__, __version_tuple__  # noqa: F401, E402


def registered_simulators(only_installed: Optional[bool] = False) -> List[str]:
    r"""Get the names of all supported simulators.

    Args:
        only_installed: If True, only include installed simulators in the
            returned list.

    Returns:
        list: Names of supported simulators.

    """
    out = _ModelEnvMeta.registered_simulators()
    if only_installed:
        out = [k for k in out if get_simulator_class(k).is_installed()]
    return out


def get_simulator_class(simulator: str,
                        class_type: Optional[str] = "engine"):
    r"""Get a simulator class.

    Args:
        simulator: Name of the simulator to get the engine class for.
        class_type: Type of simulator class to return.

    Returns:
        type: Simulator class.

    """
    if class_type == "env":
        return _ModelEnvMeta.get_simulator_env(simulator)
    env_cls = get_simulator_class(simulator, "env")
    if class_type == "engine":
        return env_cls.MODEL_ENGINE_CLASS
    elif class_type == "file":
        return env_cls.MODEL_ENGINE_CLASS.INPUT_FILE_TYPE
    elif class_type == "prompt_generator":
        return env_cls.LLM_PROMPT_GENERATOR_CLASS
    raise ValueError(f"Unsupported file type \"{simulator}\"")


def run(simulator: str, timestep: int = 0, **kwargs: Any) -> str:
    r"""Run a simulation.

    Args:
        simulator: Name of the simulator to run.
        timestep: Time between actions (in days). 0 for continuous.
        **kwargs: Additional keyword arguments are passed along to
            the engine create_and_run method.

    Returns:
        str: The path to the simulator output.

    """
    engine_cls = get_simulator_class(simulator, "engine")
    return engine_cls.create_and_run(timestep=timestep, **kwargs)


def replace_data_dir(data_dir: Optional[str] = None,
                     disable_downloads: Optional[bool] = False,
                     prev: Optional[dict] = None):
    r"""Context that replaces the data directory used for downloaded
    files and/or disables data downloads.

    Args:
        data_dir: Directory that should be used inside the context.
        disable_downloads: If True, downloads will be disabled.
        prev: Dictionary where previous attributes should be stored.

    """
    from .data import FileMeta
    if not (data_dir or disable_downloads):
        return
    if prev is None:
        prev = {}

    def fake_download_data(*args, **kwargs):
        raise RuntimeError("Download called")

    categories = list(FileMeta._registry.keys())
    for category in categories:
        prev[category] = {}
        for k, v in FileMeta.get_registry(category).items():
            if not hasattr(v, "DEFAULT_CACHE_DIR"):
                continue
            prev[category][v] = {}
            if data_dir:
                prev[category][v]['DEFAULT_CACHE_DIR'] = (
                    v.DEFAULT_CACHE_DIR)
                v.DEFAULT_CACHE_DIR = data_dir
            if disable_downloads:
                prev[category][v]['download_and_save_data'] = (
                    v.download_and_save_data)
                v.download_and_save_data = fake_download_data


@contextlib.contextmanager
def temporary_data_dir(data_dir: Optional[str] = None,
                       disable_downloads: Optional[bool] = False):
    r"""Context that replaces the data directory used for downloaded
    files and/or disables data downloads.

    Args:
        data_dir: Directory that should be used inside the context.
        disable_downloads: If True, downloads will be disabled.

    """
    prev = {}
    replace_data_dir(
        data_dir=data_dir,
        disable_downloads=disable_downloads,
        prev=prev
    )
    try:
        yield
    finally:
        for category, replacements in prev.items():
            for cls, attr in replacements.items():
                for k, v in attr.items():
                    setattr(cls, k, v)


__all__ = [
    "ApsimXFile", "ApsimXEngine", "ApsimXEnv",
]
