"""Atomic publication with bounded Windows reader/sharing-conflict retries."""
import os
import time


def replace_file(source, destination):
    """Publish a closed temporary file; never rerun the work that produced it.

    Windows readers can briefly prevent replacing an otherwise writable file.
    Preserve the previous complete file throughout retry, and propagate lasting
    permission failures and all unrelated errors. No unlink-before-replace gap.
    """
    delays = (.02, .04, .08, .16, .32, .5, .5)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == len(delays):
                raise
            time.sleep(delays[attempt])
