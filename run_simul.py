if __name__ == "__main__":
    try:
        import uvicorn
    except ModuleNotFoundError:
        raise SystemExit("uvicorn이 없습니다. `pip install -r requirements.txt` 먼저 실행하세요.")

    uvicorn.run("gemmini_simul.server:app", host="0.0.0.0", port=8010, reload=True)
