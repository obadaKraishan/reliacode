"""Waiting for the drive, so that what reliacode writes survives a loss of power.

The system keeps what a program writes in memory for a while before the drive gets it. That is safe
when the program stops, but not when the power fails. A ledger and the two kinds of state file say
which calls were made and which batches were sent, so whatever they lose could be asked, and paid
for, again. That is why they wait here until the drive has their data.
"""

import errno
import os
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has none
    fcntl = None  # type: ignore[assignment]

#: The errors that say that the data did not get to the drive. They always stop the run.
_NOT_WRITTEN = (errno.EIO, errno.ENOSPC, errno.EDQUOT)
#: The errors of a file or folder that cannot be waited for, such as /dev/null on Linux.
_NO_WAIT = (errno.EINVAL, errno.ENOTSUP)


def wait_for_drive(handle: int) -> None:
    """Wait until the drive has everything that was written to an open file or folder.

    On a Mac, ``os.fsync`` hands the data to the drive and does not wait until it is written, so
    there the drive itself is asked to finish. Some drives do not know that request, for example
    some network drives. For them ``os.fsync`` is the best there is.
    """
    full_sync = getattr(fcntl, "F_FULLFSYNC", None)  # only macOS has it
    if full_sync is not None:
        try:
            fcntl.fcntl(handle, full_sync)
            return
        except OSError as error:
            if error.errno in _NOT_WRITTEN:
                raise
    try:
        os.fsync(handle)
    except OSError as error:
        if error.errno not in _NO_WAIT:
            raise


def wait_for_name(path: Path) -> None:
    """Wait until the drive has the name of a file that was just created or replaced.

    The name is in the folder, not in the file: without this, a loss of power could bring back the
    old file, or none. Windows does not let a program open a folder. There, a wait for the file
    under its new name takes the name along.
    """
    for place, how in ((path.parent, os.O_RDONLY), (path, os.O_RDWR)):
        try:
            handle = os.open(place, how)
        except OSError:
            continue
        try:
            wait_for_drive(handle)
        finally:
            os.close(handle)
        return


def write_whole(path: Path, content: bytes) -> None:
    """Write a file in full, by way of a file beside it, so that it is never half written. The new
    file takes the place of the old one only when the drive has its data."""
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as file:
        file.write(content)
        file.flush()
        wait_for_drive(file.fileno())
    os.replace(partial, path)
    wait_for_name(path)
