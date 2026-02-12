#!/bin/bash
# Gemmini Simul용 ngrok 실행 스크립트
# 사용법: ./start_ngrok.sh [AUTHTOKEN]

set -e

AUTHTOKEN="${1:-}"

if [ -z "$AUTHTOKEN" ]; then
    if ! grep -q "authtoken:" ~/.config/ngrok/ngrok.yml 2>/dev/null; then
        echo "Error: ngrok authtoken이 설정되지 않았습니다."
        echo ""
        echo "사용법:"
        echo "  1) https://dashboard.ngrok.com/get-started/your-authtoken 에서 토큰 복사"
        echo "  2) ./start_ngrok.sh <YOUR_AUTHTOKEN>"
        echo ""
        echo "또는 직접 설정:"
        echo "  ngrok config add-authtoken <YOUR_AUTHTOKEN>"
        exit 1
    fi
else
    echo "Setting ngrok authtoken..."
    ngrok config add-authtoken "$AUTHTOKEN"
fi

echo "Starting ngrok tunnel to http://127.0.0.1:8010..."
echo "Press Ctrl+C to stop"
echo ""

echo "서버가 먼저 떠 있어야 합니다:"
echo "  python run_simul.py"
echo ""

if command -v curl >/dev/null 2>&1; then
    if ! curl -fsS "http://127.0.0.1:8010/" >/dev/null 2>&1; then
        echo "WARNING: 서버가 http://127.0.0.1:8010 에서 응답하지 않습니다."
        echo "  다른 터미널에서 서버를 먼저 켜주세요:"
        echo "    python run_simul.py"
        echo ""
    fi
fi

ngrok http http://127.0.0.1:8010
