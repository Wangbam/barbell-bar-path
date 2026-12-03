"""
포터블(embeddable) 파이썬의 ._pth 파일을 보정한다.
embeddable 배포판은 ._pth 가 sys.path 를 전부 지정하므로,
site-packages 와 프로그램 폴더(..)를 명시해 주지 않으면 import 가 실패한다.
run_windows_no_python.bat 이 자동으로 호출한다.
"""
import glob
import os
import sys

base = os.path.dirname(os.path.abspath(sys.executable))
found = glob.glob(os.path.join(base, "python*._pth"))
if not found:
    print("._pth 파일이 없습니다 (일반 파이썬으로 보입니다) - 건너뜁니다.")
    sys.exit(0)

for path in found:
    with open(path, encoding="utf-8") as f:
        raw = f.read().splitlines()

    lines = []
    for line in raw:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower() == "import site":
            continue
        if s not in lines:
            lines.append(s)

    for extra in ("Lib\\site-packages", ".."):
        if extra not in lines:
            lines.append(extra)
    lines.append("import site")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("보정 완료:", path)
    for line in lines:
        print("   ", line)
