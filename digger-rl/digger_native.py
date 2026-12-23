"""Headless native Digger (Digger Remastered C sources, no emulator).

`native/` builds the game from ~/git/sobomax/digger with a headless
platform layer: one game tick per call, a 640x400 indexed framebuffer, keys
held as a bitmask, no sound. The game keeps all state in C globals, so each
environment is its own copy of libdigger_core.dylib, loaded by
native/vec.c, which steps them on a thread pool and does frame skip,
frame stacking, downsampling and auto-reset in C.

    vec = NativeVecEnv(num_envs=64)
    obs = vec.reset()                              # (N, stack*C, H, W) uint8
    obs, rew, done, info = vec.step(actions)       # actions: (N,) int

Actions are DiggerEnv's: 0 NOOP, 1 LEFT, 2 RIGHT, 3 UP, 4 DOWN, 5 FIRE.
One step = `skip` game ticks (the game updates at ~15 Hz; a DOSBox agent
step of 4 video frames was ~0.85 of a tick). Reward is the raw score delta.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

NATIVE = Path(__file__).parent.resolve() / "native"
CORE = NATIVE / "libdigger_core.dylib"
VEC = NATIVE / "libdigger_vec.dylib"

# vec.c output columns
O_DONE, O_GAMEOVER, O_DEATH, O_SCORE, O_LIVES, O_LEVEL, O_EP_TICKS, \
    O_GAME_TICKS, O_LEVEL_UP, O_DIGX, O_DIGY, O_LIFE_TICKS = range(12)
O_SRC = slice(12, 18)   # points this step by source, SOURCES order
O_N = 18
SOURCES = ("emerald", "octave", "gold", "kill", "eatm", "cherry")

_copies_dir: Path | None = None
_copies: list[str] = []


def _core_copies(n: int) -> list[str]:
    """n distinct files of the core library: dlopen shares one image per
    file, and one image is one game."""
    global _copies_dir
    if _copies_dir is None:
        _copies_dir = Path(tempfile.mkdtemp(prefix="digger_native_"))
    while len(_copies) < n:
        p = _copies_dir / f"core_{len(_copies)}.dylib"
        shutil.copyfile(CORE, p)
        _copies.append(str(p))
    return _copies[:n]


_lib = None


def _vec_lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(str(VEC))
        _lib.vec_create.restype = ctypes.c_void_p
        _lib.vec_create.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_uint32]
        for name in ("vec_reset", "vec_step", "vec_destroy", "vec_shape"):
            getattr(_lib, name).restype = None
        _lib.vec_shape.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _lib.vec_reset.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _lib.vec_step.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
        _lib.vec_destroy.argtypes = [ctypes.c_void_p]
    return _lib


class NativeVecEnv:
    """Instances are allocated from a process-wide pool of library copies:
    two live NativeVecEnvs must not share a copy, so each takes the next
    `num_envs` copies after those of envs created before it."""

    _next_copy = 0

    def __init__(self, num_envs: int = 64, threads: int | None = None,
                 skip: int = 1, stack: int = 4, down: int = 2,
                 rgb: bool = False, episodic_life: bool = True,
                 max_ep_ticks: int = 0, max_level: int = 1,
                 start_prob: float = 0.0, rng: bool = True, seed: int = 0):
        lib = _vec_lib()
        first = NativeVecEnv._next_copy
        NativeVecEnv._next_copy += num_envs
        paths = _core_copies(first + num_envs)[first:]
        arr = (ctypes.c_char_p * num_envs)(*[p.encode() for p in paths])
        if threads is None:
            threads = min(num_envs, os.cpu_count() or 1)
        self.num_envs = num_envs
        self._h = lib.vec_create(num_envs, arr, threads, skip, stack, down,
                                 int(rgb), int(episodic_life), max_ep_ticks,
                                 max_level, start_prob, int(rng), seed)
        if not self._h:
            raise RuntimeError("vec_create failed")
        shape = np.zeros(3, np.int32)
        lib.vec_shape(self._h, shape.ctypes.data)
        self.obs_shape = tuple(int(s) for s in shape)
        self._obs = np.zeros((num_envs,) + self.obs_shape, np.uint8)
        self._rew = np.zeros(num_envs, np.float32)
        self._out = np.zeros((num_envs, O_N), np.int32)
        self._act = np.zeros(num_envs, np.int64)

    def reset(self) -> np.ndarray:
        _lib.vec_reset(self._h, self._obs.ctypes.data)
        return self._obs.copy()

    def step(self, actions):
        self._act[:] = actions
        _lib.vec_step(self._h, self._act.ctypes.data, self._obs.ctypes.data,
                      self._rew.ctypes.data, self._out.ctypes.data)
        o = self._out
        info = {
            "gameover": o[:, O_GAMEOVER].astype(bool),
            "death": o[:, O_DEATH].astype(bool),
            "score": o[:, O_SCORE].copy(),
            "lives": o[:, O_LIVES].copy(),
            "level": o[:, O_LEVEL].copy(),
            "ep_ticks": o[:, O_EP_TICKS].copy(),
            "level_up": o[:, O_LEVEL_UP].astype(bool),
            "life_ticks": o[:, O_LIFE_TICKS].copy(),
            "src": o[:, O_SRC].copy(),
        }
        return (self._obs.copy(), self._rew.copy(),
                o[:, O_DONE].astype(bool), info)

    def close(self) -> None:
        if self._h:
            _lib.vec_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


_KEYS = (0, 0x08, 0x04, 0x01, 0x02, 0x10)  # NOOP LEFT RIGHT UP DOWN FIRE
_INFO = ("score lives level levdone alive deathstage x y h v emeralds ticks "
         "running palette inten dead bonusmode recharge").split() + \
    [f"src_{s}" for s in SOURCES]


class NativeGame:
    """One game, stepped from Python one tick at a time (no thread pool).
    For teachers, probes and tests; training uses NativeVecEnv."""

    _next_copy = 1 << 20      # own range of copies, apart from the vec envs

    def __init__(self):
        idx = NativeGame._next_copy
        NativeGame._next_copy += 1
        global _copies_dir
        _core_copies(0)
        path = _copies_dir / f"game_{idx}.dylib"
        shutil.copyfile(CORE, path)
        self._l = ctypes.CDLL(str(path))
        self._l.dg_screen.restype = ctypes.POINTER(ctypes.c_uint8)
        self._l.dg_info.argtypes = [ctypes.c_void_p]
        self._l.dg_state.argtypes = [ctypes.c_void_p]
        self._l.dg_reset.argtypes = [ctypes.c_int, ctypes.c_uint32,
                                     ctypes.c_int]
        self._l.dg_tick.argtypes = [ctypes.c_uint8]
        self._l.dg_save.argtypes = [ctypes.c_void_p]
        self._l.dg_load.argtypes = [ctypes.c_void_p]
        self._l.dg_snapshot_size.restype = ctypes.c_size_t
        self._l.dg_play.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._l.dg_play_stop.argtypes = [ctypes.c_uint32]
        self._info = np.zeros(self._l.dg_info_len(), np.int32)
        self._state = np.zeros(self._l.dg_state_len(), np.int32)
        self.snapshot_size = int(self._l.dg_snapshot_size())

    def save(self, out: np.ndarray | None = None) -> np.ndarray:
        """Exact snapshot of the whole game (~0.3 MB). Restore it with
        load() on this same NativeGame only."""
        if out is None:
            out = np.empty(self.snapshot_size, np.uint8)
        self._l.dg_save(out.ctypes.data)
        return out

    def load(self, snap: np.ndarray) -> None:
        self._l.dg_load(snap.ctypes.data)

    def reset(self, level: int = 1, seed: int = 0, rng: bool = True) -> None:
        """New game; returns once the digger is on screen."""
        self._l.dg_reset(level, seed & 0xffffffff, int(rng))
        while not self.info()["alive"]:
            self._l.dg_tick(0)

    def tick(self, action: int) -> None:
        self._l.dg_tick(_KEYS[action])

    def play(self, drf: bytes) -> None:
        """Start replaying a single-player .drf recording (raises ValueError
        for other modes); tick() then steps it, ignoring its action, and
        play_last() gives the input the recording supplied."""
        self._drf = drf                 # the core reads it during dg_play
        if self._l.dg_play(drf, len(drf)) != 0:
            raise ValueError("not a single-player DRF")

    def play_flags(self) -> int:
        """For the recording being played: bit 1 pre-1998 monster bug
        (kludge), bit 2 non-standard level maps or bonus score."""
        return int(self._l.dg_play_flags())

    def play_stop(self, seed: int = 0) -> None:
        """Hand the replayed game to tick()'s actions from the next tick
        (dg_save/dg_load keep the playback state, so a snapshot taken
        before this resumes the recording)."""
        self._l.dg_play_stop(seed & 0xffffffff)

    def play_last(self) -> tuple[int, bool] | None:
        """(direction, fire) the recording supplied at the last tick it was
        read: direction is None or one of "right", "up", "left", "down"."""
        v = self._l.dg_play_last()
        if v == -2:
            return None
        d = (v & 0xff) - 256 if (v & 0xff) > 127 else v & 0xff
        return {-1: None, 0: "right", 2: "up", 4: "left", 6: "down"}[d], bool(v & 0x100)

    def info(self) -> dict:
        self._l.dg_info(self._info.ctypes.data)
        return dict(zip(_INFO, self._info.tolist()))

    def screen(self) -> np.ndarray:
        """640x400 palette indices (view, valid until the next tick)."""
        return np.ctypeslib.as_array(self._l.dg_screen(), (400, 640))

    def raw_state(self) -> np.ndarray:
        self._l.dg_state(self._state.ctypes.data)
        return self._state

    def state(self):
        """tools.game_state.GameState, as extract_state_ram builds it from
        DOSBox RAM."""
        from tools.game_state import (BagPos, CHERRY_TILE, DIR_NONE,
                                      DiggerPos, GameState, MHEIGHT,
                                      MonsterPos, MWIDTH, _ram_tile)
        s = self.raw_state()
        st = GameState()
        x, y, d, alive, stage, recharge, notfiring, lives = s[:8].tolist()
        col, row = _ram_tile(x, y)
        st.digger = DiggerPos(col=col, row=row, dir=d,
                              alive=stage == 1 and alive != 0,
                              can_fire=recharge == 0 and notfiring != 0,
                              x=x, y=y)
        st.lives, st.death_stage = lives, stage
        st.dying = not st.digger.alive
        st.emeralds = (s[8:158] != 0).reshape(MHEIGHT, MWIDTH)
        if s[158]:
            st.cherry = CHERRY_TILE
        st.bonus_mode = bool(s[159])
        st.bonus_time = int(s[160]) if st.bonus_mode else 0
        st.level, st.level_done = int(s[161]), bool(s[162])
        st.dirt = ((s[163:313] & 0x2000) != 0).reshape(MHEIGHT, MWIDTH)
        for m in s[313:343].reshape(6, 5):
            if not m[0]:
                continue
            col, row = _ram_tile(int(m[1]), int(m[2]))
            st.monsters.append(MonsterPos(
                col=col, row=row, dir=int(m[3]), is_hobbin=not m[4],
                cx=2 * int(m[1]) + 15, cy=2 * int(m[2]) + 9))
        st.monsters_spawned, st.monster_quota, st.monsters_max_on_screen = \
            (int(v) for v in s[343:346])
        st.cherry_pending = bool(s[346])
        for b in s[347:382].reshape(7, 5):
            if not b[0]:
                continue
            col, row = _ram_tile(int(b[1]), int(b[2]))
            st.bags.append(BagPos(col=col, row=row,
                                  moving=int(b[3]) != DIR_NONE,
                                  broken=int(b[4]) != 0))
        st.score = self.info()["score"]
        return st


def _bench() -> None:
    import time
    for n, thr in ((1, 1), (64, 8), (256, 10)):
        v = NativeVecEnv(num_envs=n, threads=thr)
        v.reset()
        rng = np.random.default_rng(0)
        steps = 2000 if n > 1 else 20000
        t = time.time()
        deaths = 0
        for _ in range(steps):
            _, r, d, info = v.step(rng.integers(0, 6, n))
            deaths += info["death"].sum()
        dt = time.time() - t
        print(f"n={n:4d} threads={thr:2d}: {n * steps / dt:9.0f} steps/s "
              f"obs {v.obs_shape} deaths {deaths}")
        v.close()


if __name__ == "__main__":
    _bench()
