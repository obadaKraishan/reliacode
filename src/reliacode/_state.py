"""State files, with which a run goes on after a stop."""

import os
from pathlib import Path


def state_path(state: object, example: str) -> Path:
    """The path of a state file, checked before anything is asked. ``example`` is a file name for
    the message about a ``state`` that is not one."""
    if (isinstance(state, str) and state.strip()) or isinstance(state, os.PathLike):
        path = Path(state)
    else:
        raise TypeError(f'state should be a file name, such as "{example}".')
    if path.is_dir():
        raise ValueError(f"The state path {path} is a folder. Give a file name inside it.")
    if not path.parent.is_dir():
        raise FileNotFoundError(
            f"The folder for the state file does not exist: {path.parent}. Create it first."
        )
    return path
