"""macOS helper: LightGBM wheels (needed by erroranalysis) link against libomp, which is not
installed without Homebrew. scikit-learn's macOS wheel ships its own libomp, so if importing
lightgbm fails we re-run the script once with DYLD_LIBRARY_PATH pointing at it.
On Linux/Windows this does nothing."""
import os
import sys


def ensure_lightgbm():
    try:
        import lightgbm  # noqa: F401
        return
    except OSError:
        if sys.platform != "darwin" or os.environ.get("_RAI_OMP_RETRY"):
            raise
    import sklearn
    dylibs = os.path.join(os.path.dirname(sklearn.__file__), ".dylibs")
    env = dict(os.environ, DYLD_LIBRARY_PATH=dylibs, _RAI_OMP_RETRY="1")
    os.execve(sys.executable, [sys.executable] + sys.argv, env)
