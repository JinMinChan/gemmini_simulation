# gemmini_simulation

사람 데이터 수집용(시뮬) 웹페이지입니다.

- **좌측**: AI가 자동으로 가공/리롤/중단을 진행 ("젬미나이 판단" 표시)
- **우측**: 사람이 버튼(가공/리롤/중단)으로 진행
- 둘 다 **동일 seed**로 시작해서 같은 초기 환경을 공유합니다.
- 사람이 먼저 끝나도 **AI는 끝까지 자동으로 진행**한 뒤, 1판의 트레젝토리를 JSON으로 저장합니다.

## 저장되는 데이터
- 저장 경로: `./records/*.json`
- 파일은 한 판당 1개 생성됩니다.
- IP는 원문 저장 대신 **해시 6자리**(`client_ip_hash6`)만 저장합니다.

## 실행 방법 (로컬)

```bash
pip install -r requirements.txt
python run_simul.py
```

브라우저에서:
- http://127.0.0.1:8010

## ngrok로 외부 공개

서버를 먼저 켜고:

```bash
python run_simul.py
```

다른 터미널에서:

```bash
./start_ngrok.sh
```

나오는 https URL을 공유하면 됩니다.

## 모델(추천 AI)

- 기본 모델 파일: `./models/best_model.zip`
- 다른 모델을 쓰고 싶으면 환경변수로 지정:

```bash
export GEMMINI_SIMUL_MODEL=/path/to/other_model.zip
```

> 참고: 모델 기반 추천은 `torch`/`sb3_contrib`가 필요합니다.
> 설치가 안 되어 있으면 서버는 자동으로 **랜덤 AI**로 동작합니다.
