import ctypes
from collections import deque
from ctypes import wintypes

import numpy as np


def minimize(pid):
    # Minimize every visible window of a process (Windows only), SC2 has no option to start minimized
    # Also by Claude Code
    user32 = ctypes.windll.user32

    def callback(hwnd, _):
        window_pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))
        if window_pid.value == pid and user32.IsWindowVisible(hwnd):
            user32.ShowWindow(hwnd, 6)  # 6 = SW_MINIMIZE
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(callback), 0)


def reachable(pathing):
    # Keep real pathable region, sometimes the map editor make a region unreachable pathable
    # Placeholder code made by Claude Code.
    height, width = pathing.shape
    labels, sizes = np.zeros(pathing.shape, int), [0]

    for start in zip(*np.nonzero(pathing)):
        if labels[start]:
            continue

        sizes.append(0)
        label          = len(sizes) - 1
        labels[start]  = label
        queue          = deque([start])

        while queue:
            y, x = queue.popleft()
            sizes[label] += 1
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < height and 0 <= nx < width and pathing[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = label
                    queue.append((ny, nx))

    return (labels == np.argmax(sizes)).astype(pathing.dtype)