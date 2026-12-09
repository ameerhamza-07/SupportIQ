from backend.config import APP_NAME
from backend.services.classifier import classify_ticket
from backend.services.priority import determine_priority


def main():

    print(f"Welcome to {APP_NAME}")

    ticket = input("Enter your complaint: ")

    category = classify_ticket(ticket)
    priority = determine_priority(ticket)

    print("\nTicket Analysis")
    print(f"Category: {category}")
    print(f"Priority: {priority}")


if __name__ == "__main__":
    main()