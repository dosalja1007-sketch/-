@echo off
chcp 65001 > nul
echo [1/3] 필수 패키지 설치 중...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo [2/3] 단일 EXE 빌드 중...
pyinstaller --noconfirm --onefile --windowed --name "GGIslandAI" main.py

echo [3/3] 빌드 완료! dist\GGIslandAI.exe 파일을 실행하세요.
pause
