# Where the packing script keeps what it makes on this Mac: the game host, the loader, the APK and the device locks. NXNATIVE_ANDROID_DATA (Ocarina Native's
# local.env sets it, apart from DroidPlay's), else ~/.local/share/nxnative/android. One function, so the packing script and the device locks never disagree about
# the folder: a lock taken in one folder would not be seen by a script looking in another.
import os
from pathlib import Path


def data_dir(env=None):
    env = os.environ if env is None else env
    if env.get('NXNATIVE_ANDROID_DATA'): return Path(env['NXNATIVE_ANDROID_DATA'])
    return Path.home() / '.local' / 'share' / 'nxnative' / 'android'
