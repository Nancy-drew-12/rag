from rag import answer_with_rag, answer_without_rag


QUESTIONS = [
    "Через сколько дней мне начислят кэшбек?",
    "Сколько любимых категорий можно выбрать?",
    "Когда сгорают стандартные бонусы?",
    "От какой суммы доставка бесплатная?",
    "Что делать, если потерял карту лояльности?",
    "Какую часть покупки можно оплатить бонусами?",
    "Можно ли изменить любимые категории до конца месяца?",
    "Какая завтра будет погода?",
    "Какой мой любимый цвет?",
    "Можно ли перевести бонусы на банковскую карту?"
]


def main():

    for i, question in enumerate(QUESTIONS, start=1):

        print("\n" + "=" * 70)
        print(f"QUESTION {i}: {question}")

        baseline = answer_without_rag(question)

        print("\nWITHOUT RAG:")
        print(baseline)

        response = answer_with_rag(question)

        print("\nWITH RAG:")
        print(response.answer)

        print("\nSOURCES:")

        for source in response.sources:
            print(
                f"- {source.chunk_id} | "
                f"Score: {source.score:.4f}"
            )

        print("\nRETRIEVED CHUNKS:")

        for chunk in response.retrieved_chunks:
            print(
                f"- {chunk.chunk_id} | "
                f"Score: {chunk.score:.4f}"
            )

        print("\nHAS ANSWER:", response.has_answer)


if __name__ == "__main__":
    main()