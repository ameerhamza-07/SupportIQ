
import json
import hashlib

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge_base"

DOCUMENT_VERSION = "1.0.0"


DOCUMENTS = [

    {
        "document_id": "KB-ACCOUNT-001",
        "filename": "account_management.md",
        "title": "ShopEase Account Management",
        "category": "ACCOUNT",
        "intents": [
            "create_account",
            "delete_account",
            "edit_account",
            "recover_password",
            "registration_problems",
            "switch_account"
        ],
        "sections": {

            "Creating an Account": """
Customers can create a ShopEase account using
a valid email address or mobile number.
Select Sign Up, provide the requested details,
create a password and complete verification.
Customers must not share verification codes
or passwords with support agents.
""",

            "Updating Account Information": """
Customers can update their name, email address
and mobile number through Account Settings.
Changes to sensitive contact information may
require identity verification. Changes do not
automatically modify existing order details.
""",

            "Password Recovery": """
Select Forgot Password on the login page.
Enter the registered email address or mobile
number and follow the verification instructions.
If access to the registered contact information
has been lost, contact customer support for
identity verification.
""",

            "Registration Problems": """
If registration fails, verify that the email
address or mobile number is entered correctly.
Check whether an account already exists.
Request a new verification code if necessary.
Persistent registration problems should be
escalated to customer support.
""",

            "Switching Accounts": """
Customers can switch accounts by signing out
of the current account and signing in with
another registered account. Orders, refunds
and saved payment information remain associated
with their original accounts.
""",

            "Account Deletion": """
Customers may request permanent account
deletion through Account Settings or customer
support. Identity verification is required.
Deletion requests are processed within 30 days,
subject to applicable record retention
requirements. Outstanding orders, disputes
or refunds may require resolution first.
""",

            "Account Security": """
Suspected unauthorized access, account
takeover or fraudulent activity must be
escalated immediately. Support agents must
never request passwords, full card details,
UPI PINs or one-time verification codes.
"""
        }
    },

    {
        "document_id": "KB-CANCEL-001",
        "filename": "cancellation_policy.md",
        "title": "ShopEase Cancellation Policy",
        "category": "CANCEL",
        "intents": [
            "cancel_order",
            "check_cancellation_fee"
        ],
        "sections": {

            "Cancellation Eligibility": """
Orders may be cancelled before dispatch.
Customers can open My Orders, select the
relevant order and choose Cancel Order
when the option is available. Cancellation
is not confirmed until the order status
shows Cancelled.
""",

            "Cancellation Fees": """
ShopEase does not charge a cancellation fee
for orders successfully cancelled before
dispatch. Eligible prepaid amounts are
refunded to the original payment method.
""",

            "Cancellation After Dispatch": """
Orders that have already been dispatched
cannot normally be cancelled. Customers
should contact support for available options.
After delivery, eligible products may be
returned under the ShopEase Refund Policy.
""",

            "Refund for Cancelled Orders": """
Approved prepaid order cancellations are
refunded to the original payment method
within 5 to 7 business days after approval.
Cash-on-delivery orders that have not been
paid do not require a monetary refund.
"""
        }
    },

    {
        "document_id": "KB-CONTACT-001",
        "filename": "customer_support.md",
        "title": "ShopEase Customer Support",
        "category": "CONTACT",
        "intents": [
            "contact_customer_service",
            "contact_human_agent"
        ],
        "sections": {

            "Support Availability": """
ShopEase customer support is available
daily from 9 AM to 9 PM Indian Standard Time.
Customers can use the Help Center to submit
support requests outside these hours.
""",

            "Contacting Customer Support": """
Open the ShopEase Help Center and select
the relevant order or issue category.
Provide a clear description and any relevant
order reference. Do not include passwords,
verification codes or full payment credentials.
""",

            "Requesting a Human Agent": """
Customers may request a human support agent
at any time. Explicit requests for a human
agent must be routed to the support queue.
The AI assistant must not prevent customers
from requesting human assistance.
""",

            "Mandatory Escalation": """
Suspected fraud, unauthorized payments,
product safety incidents, account compromise,
unresolved payment disputes and uncertain
policy interpretations require human review.
The AI assistant must not claim that an
escalated issue has already been resolved.
"""
        }
    },

    {
        "document_id": "KB-DELIVERY-001",
        "filename": "delivery_policy.md",
        "title": "ShopEase Delivery Policy",
        "category": "DELIVERY",
        "intents": [
            "delivery_options",
            "delivery_period"
        ],
        "sections": {

            "Standard Delivery": """
Standard delivery normally takes 3 to 7
business days after dispatch. Actual delivery
dates depend on product availability, delivery
location and courier operations.
The estimated delivery date displayed for
the order should be used when available.
""",

            "Express Delivery": """
Express delivery normally takes 1 to 2
business days after dispatch for eligible
products and serviceable locations.
Availability and additional charges are
displayed during checkout.
""",

            "Shipping Charges": """
Standard shipping is free for eligible
orders valued at 999 Indian rupees or more.
Eligible orders below this amount have a
standard shipping charge of 49 Indian rupees.
Any express delivery charges are displayed
before payment.
""",

            "Delayed Delivery": """
Customers can check the estimated delivery
date and tracking information in My Orders.
If an order remains undelivered after its
estimated delivery date, contact customer
support for investigation. Delivery dates
must not be guaranteed without confirmation.
""",

            "Failed Delivery Attempts": """
If delivery fails because the customer is
unavailable or the address is inaccessible,
the courier may attempt delivery again.
Customers should follow the tracking
instructions or contact support.
"""
        }
    },

    {
        "document_id": "KB-FEEDBACK-001",
        "filename": "feedback_policy.md",
        "title": "ShopEase Feedback and Complaints",
        "category": "FEEDBACK",
        "intents": [
            "review",
            "complaint"
        ],
        "sections": {

            "Submitting Product Reviews": """
Customers can submit product reviews from
My Orders after receiving a product.
Reviews should describe genuine experiences
and must not contain personal information,
abusive content or misleading claims.
""",

            "Editing Reviews": """
Customers can manage their submitted reviews
through their account when editing options
are available. Reviews may be moderated for
violations of ShopEase content guidelines.
""",

            "Submitting Complaints": """
Customers can submit complaints through
the Help Center by selecting the relevant
order or service issue. Include a description
of the problem and supporting information
where appropriate.
""",

            "Complaint Escalation": """
Complaints involving financial loss, repeated
unresolved issues, suspected fraud or product
safety must be escalated according to the
support team's priority rules. A complaint
submission does not guarantee compensation.
"""
        }
    },

    {
        "document_id": "KB-INVOICE-001",
        "filename": "invoice_policy.md",
        "title": "ShopEase Invoice Policy",
        "category": "INVOICE",
        "intents": [
            "check_invoice",
            "get_invoice"
        ],
        "sections": {

            "Downloading Invoices": """
Customers can download available invoices
from My Orders by selecting the relevant
order and choosing Download Invoice.
Invoices become available after the order
has been invoiced by the seller.
""",

            "Checking Invoice Details": """
Invoices may contain the order reference,
product prices, applicable taxes, shipping
charges, discounts and seller information.
Customers should compare invoice details
with the confirmed order summary.
""",

            "Incorrect Invoice Information": """
Customers who identify incorrect invoice
details should contact support with the
order reference and a description of the
discrepancy. Corrections are subject to
seller verification and applicable rules.
""",

            "Missing Invoices": """
If an invoice is not available in My Orders,
customers should check whether the order
has been invoiced. Persistent missing
invoice issues should be referred to support.
"""
        }
    },

    {
        "document_id": "KB-ORDER-001",
        "filename": "order_management.md",
        "title": "ShopEase Order Management",
        "category": "ORDER",
        "intents": [
            "place_order",
            "track_order",
            "change_order",
            "cancel_order"
        ],
        "sections": {

            "Placing an Order": """
Select a product, add it to the cart and
proceed to checkout. Confirm the delivery
address, delivery option and payment method.
An order is confirmed when ShopEase provides
a successful order confirmation.
""",

            "Tracking an Order": """
Open My Orders and select the relevant
order to view its current status and
available tracking information.
Typical statuses include Confirmed,
Processing, Dispatched, Out for Delivery,
Delivered and Cancelled.
""",

            "Changing an Order": """
Changes to product quantity or selected
items may not be possible after confirmation.
Before dispatch, customers may be able to
cancel the original order and place a new
order. Availability must be checked first.
""",

            "Order Cancellation": """
Orders may be cancelled before dispatch
without a cancellation fee. Orders that
have already been dispatched cannot normally
be cancelled. Refer to the ShopEase
Cancellation Policy for full conditions.
""",

            "Missing Order Confirmation": """
If payment was attempted but no order
confirmation was received, check My Orders
and the payment status. Avoid making
repeated payments until the original
transaction status has been established.
Contact support if the issue remains unresolved.
"""
        }
    },

    {
        "document_id": "KB-PAYMENT-001",
        "filename": "payment_policy.md",
        "title": "ShopEase Payment Policy",
        "category": "PAYMENT",
        "intents": [
            "check_payment_methods",
            "payment_issue"
        ],
        "sections": {

            "Accepted Payment Methods": """
ShopEase supports eligible credit cards,
debit cards, UPI, net banking and
cash on delivery. Available payment
methods depend on the product, order
value and delivery location.
""",

            "Failed Payments": """
If a payment fails, check the transaction
status and whether an order was created.
Customers should avoid repeated payment
attempts while an earlier transaction
remains pending or unresolved.
""",

            "Money Deducted Without Order Confirmation": """
If money is deducted but no order is
confirmed, retain the transaction reference
and check the payment status. Contact
customer support for investigation.
If the issue remains unresolved after
48 hours, escalate it for further review.
A reversal timeline must not be guaranteed
without confirmation from the payment provider.
""",

            "Duplicate or Unauthorized Charges": """
Duplicate charges and suspected unauthorized
transactions require human investigation.
Customers should contact support and their
payment provider where appropriate.
Unauthorized transactions must be treated
as urgent security-related issues.
""",

            "Payment Security": """
ShopEase support must never request full
card numbers, CVV codes, UPI PINs, passwords
or one-time verification codes. Customers
should complete payments only through
authorized checkout interfaces.
"""
        }
    },

    {
        "document_id": "KB-REFUND-001",
        "filename": "refund_policy.md",
        "title": "ShopEase Refund and Return Policy",
        "category": "REFUND",
        "intents": [
            "get_refund",
            "track_refund",
            "check_refund_policy"
        ],
        "sections": {

            "Return Eligibility": """
Eligible products may be returned within
7 calendar days of delivery. Products
must satisfy the return conditions
displayed on their product pages.
Original accessories and packaging may
be required for verification.
""",

            "Non-Returnable Products": """
Certain hygiene products, consumables,
customized items and products marked
non-returnable are not eligible for
standard change-of-mind returns.
Damaged, defective or incorrect products
may still qualify for investigation
and an appropriate remedy.
""",

            "Damaged or Incorrect Products": """
Customers should report damaged, defective
or incorrect products within 48 hours
of delivery through the Help Center.
Supporting photographs may be requested.
Replacement or refund eligibility is
determined after verification.
Product safety incidents require
immediate human escalation.
""",

            "Requesting a Refund": """
Open My Orders, select the relevant
product and choose the available return
or refund option. Provide the requested
reason and supporting information.
Refund requests remain subject to
eligibility checks and approval.
""",

            "Refund Processing Time": """
Approved refunds are normally processed
within 5 to 7 business days after approval.
Prepaid refunds are returned to the
original payment method. Cash-on-delivery
refunds require a supported refund method.
Payment providers may introduce additional
settlement delays.
""",

            "Tracking a Refund": """
Customers can view refund status from
My Orders or the relevant support request.
If an approved refund has not been
processed within the stated period,
contact customer support with the
order and refund reference.
""",

            "Refund Limitations": """
The AI assistant must not approve a
refund, guarantee compensation or claim
that money has been transferred without
verified transaction information.
Exceptions require authorized human review.
"""
        }
    },

    {
        "document_id": "KB-SHIPPING-001",
        "filename": "shipping_address.md",
        "title": "ShopEase Shipping Address Policy",
        "category": "SHIPPING",
        "intents": [
            "set_up_shipping_address",
            "change_shipping_address"
        ],
        "sections": {

            "Adding a Shipping Address": """
Customers can add delivery addresses
through Account Settings or during checkout.
Provide the recipient name, complete
address, postal code and contact number.
Delivery availability depends on the
serviceability of the location.
""",

            "Managing Saved Addresses": """
Customers can edit or remove saved
addresses and select a default delivery
address. Updating a saved address does
not automatically change the address
associated with an existing order.
""",

            "Changing an Existing Order Address": """
Delivery addresses may be changed before
dispatch when the order supports address
modification. Customers should open
My Orders and check the available options.
Changes after dispatch are not guaranteed
and require support or courier assistance.
"""
        }
    },

    {
        "document_id": "KB-SUBSCRIPTION-001",
        "filename": "subscription_policy.md",
        "title": "ShopEase Newsletter Subscription",
        "category": "SUBSCRIPTION",
        "intents": [
            "newsletter_subscription"
        ],
        "sections": {

            "Subscribing to the Newsletter": """
Customers may subscribe to ShopEase
newsletters through account communication
preferences. Newsletters may contain
product announcements, offers and
company updates.
""",

            "Unsubscribing from the Newsletter": """
Customers can unsubscribe through account
communication preferences or the unsubscribe
link in a marketing email. Preference
changes may take up to 48 hours to
be reflected in marketing communications.
""",

            "Transactional Notifications": """
Unsubscribing from marketing newsletters
does not stop essential order confirmations,
delivery notifications, security alerts
or refund-related communications.
"""
        }
    }
]


def normalize_text(text):

    return " ".join(text.split())


def create_knowledge_base():

    KNOWLEDGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_documents = []

    for document in DOCUMENTS:

        lines = [
            f"# {document['title']}",
            ""
        ]

        for heading, content in (
            document["sections"].items()
        ):

            lines.extend([
                f"## {heading}",
                "",
                normalize_text(content),
                ""
            ])

        text = "\n".join(lines)

        path = (
            KNOWLEDGE_DIR
            / document["filename"]
        )

        if path.exists():

            existing_text = path.read_text(
                encoding="utf-8"
            )

            if existing_text != text:

                raise RuntimeError(
                    f"Existing document differs: {path.name}. "
                    "Review and version the changes first."
                )

        else:

            path.write_text(
                text,
                encoding="utf-8"
            )

        manifest_documents.append({
            "document_id": document["document_id"],
            "filename": document["filename"],
            "title": document["title"],
            "category": document["category"],
            "document_version": DOCUMENT_VERSION,
            "intents": document["intents"],
            "sections": len(document["sections"]),
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        })

    manifest = {
        "knowledge_base": "ShopEase",
        "fictional": True,
        "version": DOCUMENT_VERSION,
        "document_count": len(manifest_documents),
        "documents": manifest_documents
    }

    manifest_path = (
        KNOWLEDGE_DIR / "manifest.json"
    )

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    print("Knowledge base created.")
    print("Documents:", len(manifest_documents))
    print(
        "Sections:",
        sum(d["sections"] for d in manifest_documents)
    )
    print("Location:", KNOWLEDGE_DIR)


if __name__ == "__main__":

    create_knowledge_base()
