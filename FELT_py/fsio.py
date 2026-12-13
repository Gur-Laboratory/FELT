"""Safe file writing for synced folders (OneDrive, Dropbox): OneDrive may refuse to overwrite a file it
manages in place (OSError Errno 22 / PermissionError). Delete the old copy first, then write, with retries."""
import os, time

def fresh(path, write, tries=5, wait=1.0):
    """Remove an existing file at `path`, then call write(path); retry if the sync client holds the file."""
    for k in range(tries):
        try:
            if os.path.exists(path):
                os.remove(path)
            write(path)
            return
        except (OSError, PermissionError):
            if k == tries - 1:
                raise
            time.sleep(wait)
