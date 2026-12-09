def determine_priority(ticket: str) -> str:

    ticket = ticket.lower()

    urgent_keywords = [
        "urgent",
        "fraud",
        "unauthorized",
        "money deducted"
    ]

    if any(word in ticket for word in urgent_keywords):
        return "High"

    return "Normal"