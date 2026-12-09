def classify_ticket(ticket: str) -> str:

    ticket = ticket.lower()

    if "refund" in ticket or "cancel" in ticket:
        return "Refund and Cancellation"

    if "payment" in ticket or "charged" in ticket:
        return "Billing and Payment"

    if "delivery" in ticket or "arrived" in ticket:
        return "Shipping and Delivery"

    if "password" in ticket or "login" in ticket:
        return "Account Management"

    return "General Inquiry"