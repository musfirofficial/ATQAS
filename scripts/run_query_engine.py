from rag.cli import run_chat


if __name__ == "__main__":
    run_chat(filter_conditions={"grade": 10, "subject": "Science P1"})
