import json

from backend.services.ticket_intelligence import (
    analyze_ticket
)


def main():

    print("=" * 50)

    print("SupportIQ - AI Customer Support")

    print("=" * 50)

    while True:

        text = input(
            "\nEnter customer request (or exit): "
        ).strip()

        if text.lower() == "exit":

            print("SupportIQ stopped.")

            break

        result = analyze_ticket(text)

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":
    main()