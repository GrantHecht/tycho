"""Idle OpenMP thread wait time set when tychopy is imported."""

import os
import subprocess
import sys
import textwrap
import unittest

_THREAD_ENV = ("KMP_BLOCKTIME", "OMP_WAIT_POLICY", "KMP_LIBRARY")
_SKIP = 77
_CHILD_CODE = """
    import ctypes
    import os
    import sys

    import tychopy
    import _tychopy

    expected = __EXPECTED__

    if expected is None:
        if "KMP_BLOCKTIME" in os.environ:
            raise AssertionError(f"KMP_BLOCKTIME={os.environ['KMP_BLOCKTIME']}")
        sys.exit(0)

    if os.environ.get("KMP_BLOCKTIME") != expected:
        raise AssertionError(
            f"KMP_BLOCKTIME={os.environ.get('KMP_BLOCKTIME')}, expected {expected}"
        )

    if sys.platform == "win32":
        path = "libiomp5md.dll"
    else:
        path = _tychopy.__file__

    try:
        kmp_get_blocktime = ctypes.CDLL(path).kmp_get_blocktime
    except (OSError, AttributeError):
        sys.exit(__SKIP__)
    kmp_get_blocktime.restype = ctypes.c_int
    kmp_get_blocktime.argtypes = []
    value = kmp_get_blocktime()
    if value != int(expected):
        raise AssertionError(f"kmp_get_blocktime()={value}, expected {expected}")
"""


@unittest.skipIf(sys.platform == "darwin", "tycho uses no OpenMP library on macOS")
class TestOpenMPWaitTime(unittest.TestCase):
    def _run_child(self, extra_env, expected):
        env = {
            key: value for key, value in os.environ.items() if key not in _THREAD_ENV
        }
        env.update(extra_env)
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        code = _CHILD_CODE.replace("__EXPECTED__", repr(expected)).replace(
            "__SKIP__", str(_SKIP)
        )
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        if result.returncode == _SKIP:
            self.skipTest("OpenMP library has no kmp_get_blocktime (sequential MKL?)")
        self.assertEqual(
            result.returncode,
            0,
            f"child failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_default_sets_one_millisecond(self):
        self._run_child({}, "1")

    def test_user_blocktime_is_kept(self):
        self._run_child({"KMP_BLOCKTIME": "50"}, "50")

    def test_omp_wait_policy_leaves_blocktime_unset(self):
        self._run_child({"OMP_WAIT_POLICY": "passive"}, None)

    def test_kmp_library_leaves_blocktime_unset(self):
        self._run_child({"KMP_LIBRARY": "throughput"}, None)


if __name__ == "__main__":
    unittest.main(exit=False)
