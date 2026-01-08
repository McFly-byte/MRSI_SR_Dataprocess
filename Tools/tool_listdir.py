# -------------------------------------------------------------------------
# FileName:          tool_listdir.py
# Author:            mcl
# Date:              2025/12/12
# Description:       输入文件夹路径，输出其目录结构
# Referred Program: 
# --------------------------------------------------------------------------
#!/usr/bin/env python3
"""

将指定文件夹的目录结构导出为文本文件（tree 风格）。
支持：是否包含隐藏文件、显示文件大小、显示修改时间。

    root：要列出的根目录（可省略，默认当前目录）。

    -o, --output：输出文件（默认 tree_output.txt）。

    --hidden：包含隐藏文件/目录（以 . 开头）。

    --size：在文件名后显示文件大小（字节）。

    --mtime：在文件名后显示最后修改时间（格式 YYYY-MM-DD HH:MM:SS）。

用法示例：
    python tool_listdir.py "D:\LMC\projects\MRSI_SR_Dataprocess\output\20251202_230542\HR" -o output.txt --size --mtime


兼容性：Python 3.6+
"""

import argparse
import pathlib
import sys
import datetime


def format_mtime(p: pathlib.Path) -> str:
    try:
        return datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')
    except Exception:
        return ''


def format_size(p: pathlib.Path) -> str:
    try:
        return f" ({p.stat().st_size} bytes)"
    except Exception:
        return ''


def tree(path: pathlib.Path, fout, prefix: str = '', show_hidden: bool = False, show_size: bool = False, show_mtime: bool = False):
    """递归写入目录结构到 fout（已打开的文件对象）。"""
    try:
        entries = sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
    except PermissionError:
        fout.write(prefix + '└── [PermissionError]\n')
        return
    except FileNotFoundError:
        fout.write(prefix + '└── [NotFound]\n')
        return

    # 过滤隐藏文件
    if not show_hidden:
        entries = [e for e in entries if not e.name.startswith('.')]

    n = len(entries)
    for idx, entry in enumerate(entries):
        connector = '└── ' if idx == n - 1 else '├── '
        if entry.is_dir():
            fout.write(prefix + connector + entry.name + '/\n')
            new_prefix = prefix + ('    ' if idx == n - 1 else '│   ')
            tree(entry, fout, new_prefix, show_hidden, show_size, show_mtime)
        else:
            line = prefix + connector + entry.name
            if show_size:
                line += format_size(entry)
            if show_mtime:
                mtime = format_mtime(entry)
                if mtime:
                    line += ' ' + mtime
            fout.write(line + '\n')


def main():
    parser = argparse.ArgumentParser(description='将文件夹目录以树形结构导出到文本文件')
    parser.add_argument('root', nargs='?', default='.', help='根目录路径（默认当前目录）')
    parser.add_argument('-o', '--output', default='tree_output.txt', help='输出文本文件（默认 tree_output.txt）')
    parser.add_argument('--hidden', action='store_true', help='包含隐藏文件/目录')
    parser.add_argument('--size', action='store_true', help='在文件名后显示文件大小（字节）')
    parser.add_argument('--mtime', action='store_true', help='在文件名后显示最后修改时间')

    args = parser.parse_args()
    root = pathlib.Path(args.root).expanduser().resolve()

    if not root.exists():
        print(f"错误：路径不存在：{root}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(args.output, 'w', encoding='utf-8') as fout:
            fout.write(str(root) + '/\n')
            tree(root, fout, prefix='', show_hidden=args.hidden, show_size=args.size, show_mtime=args.mtime)
    except OSError as e:
        print(f"写入输出文件失败：{e}", file=sys.stderr)
        sys.exit(1)

    print(f"目录结构已保存到：{args.output}")


if __name__ == '__main__':
    main()
