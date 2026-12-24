"""payload_release：子机 / 载荷释放问题的独立核心（不依赖 Isaac Gym）。"""
import builtins

import warp as _wp


def _open_utf8(path, mode="r", *args, **kwargs):
    if "b" not in mode and len(args) < 2:
        kwargs.setdefault("encoding", "utf-8")
    return builtins.open(path, mode, *args, **kwargs)


# Warp 1.0 用系统默认编码写内核源码缓存，遇到中文注释会报 ascii 编码错误；这里固定成 UTF-8。
_wp.context.open = _open_utf8
