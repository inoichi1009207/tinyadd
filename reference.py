"""在临时目录中运行参考答案。练习区的文件保持原样。"""

import argparse
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(
        description=__doc__, epilog="例如 python reference.py basics --quick --device cpu"
    )
    p.add_argument("stage", choices=["basics", "carry"])
    p.add_argument("--check", action="store_true", help="执行该阶段的全部自测")
    args, training_args = p.parse_known_args()
    if args.check and training_args:
        p.error("--check 不接收训练参数")
    with TemporaryDirectory() as directory:
        for folder in (ROOT / args.stage, ROOT / "solutions" / args.stage):
            for src in folder.iterdir():
                if src.suffix in (".py", ".csv"):
                    copy2(src, directory)
        if args.check:
            commands = (
                [["lab_check.py"], ["check.py", "6"]] if args.stage == "basics" else [["check.py"]]
            )
        else:
            commands = [["fit.py", *training_args]]
        for script, *params in commands:
            result = subprocess.run([sys.executable, str(Path(directory) / script), *params])
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
