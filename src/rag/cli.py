from .engine import query


def run_chat(filter_conditions=None):
    while True:
        try:
            user_query = input("\nAsk something (type exit to close): ")
        except EOFError:
            break
        if user_query.strip().lower() == "exit":
            break

        if not user_query.strip():
            continue

        print("\nSearching textbooks & thinking...\n")

        answer, citations = query(question=user_query, filter_conditions=filter_conditions)

        print("=" * 60)
        print(answer)
        print("=" * 60)

        if citations:
            print("\n📚 Sources:")
            for c in citations:
                print(
                    f"  • {c['document']} | Ch.{c['chapter_number']}: {c['chapter_title']}"
                    f" | Page {c['book_page']}"
                )


def main():
    run_chat()
