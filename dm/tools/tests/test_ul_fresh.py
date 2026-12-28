"""The unlocked pacer's rule for a trial that fails just after a load (dm/gfx/nvn/ul_fresh.h), and that ul_tick asks it."""
import os, subprocess, tempfile, unittest
NVN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gfx", "nvn")
SRC = r"""
#include <stdio.h>
#include "ul_fresh.h"
int main(void) {
    const uint64_t s = 1000000000ull, t = 70 * s;
    printf("%d %d %d %d %d %d\n", ul_fresh(0, 2 * s), ul_fresh(t, t), ul_fresh(t, t + s / 2), ul_fresh(t, t + 4 * s - 1), ul_fresh(t, t + 4 * s), ul_fresh(t, t - 1));
    return 0;
}
"""


class UlFresh(unittest.TestCase):
    def test_window(self):
        with tempfile.TemporaryDirectory() as d:
            c, x = os.path.join(d, "t.c"), os.path.join(d, "t")
            with open(c, "w") as f:
                f.write(SRC)
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Werror", "-I", NVN, c, "-o", x], check=True)
            self.assertEqual(subprocess.run([x], capture_output=True, text=True, check=True).stdout.split(), ["0", "1", "1", "1", "0", "0"])

    def test_pacer_asks(self):
        with open(os.path.join(NVN, "hle_nvn.c"), encoding="utf-8") as f:
            s = f.read()
        self.assertIn("void_ = !ok && fr_on && ul_fresh(fresh, tnow)", s)
        self.assertIn("getenv(\"DM_FPS_UNLOCK_FRESH\"); fr_on = e && *e == '1';", s)   # off unless asked for
        self.assertIn("lt_end = fresh = tnow", s)   # a light stretch's end
        self.assertIn("lt_end = 0; fresh = tnow;", s)   # a load of a second or more


if __name__ == "__main__":
    unittest.main()
