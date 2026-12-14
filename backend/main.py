
import argparse
import json

from backend.services.ticket_intelligence import (
    analyze_ticket
)


def main():

    parser = argparse.ArgumentParser(
        description="SupportIQ Ticket Intelligence"
    )

    parser.add_argument(

        "--classifier",

        choices=["tfidf", "semantic"],

        default="semantic"
    )

    args = parser.parse_args()

    print("=" * 55)

    print("SupportIQ - AI Customer Support System")

    print("Classifier:", args.classifier)

    print("Type 'exit' to stop.")

    print("=" * 55)

    while True:

        try:

            text = input(
                "\nCustomer request: "
            )

        except (KeyboardInterrupt, EOFError):

            print("\nExiting SupportIQ.")

            break

        if text.strip().lower() == "exit":

            break

        result = analyze_ticket(

            text,

            classifier_backend=args.classifier
        )

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":

    main()
