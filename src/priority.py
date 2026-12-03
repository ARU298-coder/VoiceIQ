
def detect_issue(text):
    text = text.lower()

    categories = {
        "Refund": [
            "refund", "money back", "reimbursement"
        ],
        "Delivery": [
            "late delivery", "delayed", "shipping",
            "not delivered", "delivery"
        ],
        "Product Quality": [
            "broken", "damaged", "defective",
            "poor quality", "not working"
        ],
        "Customer Support": [
            "customer service", "support",
            "no response", "unhelpful"
        ],
        "Payment": [
            "charged twice", "payment failed",
            "transaction", "deducted"
        ]
    }

    detected = []

    for category, keywords in categories.items():
        if any(word in text for word in keywords):
            detected.append(category)

    return detected if detected else ["Other"]


def predict_priority(text):
    text = text.lower()

    critical_keywords = [
        "fraud", "scam", "stolen money",
        "identity theft"
    ]

    high_keywords = [
        "refund not received", "charged twice",
        "broken", "damaged", "not delivered"
    ]

    medium_keywords = [
        "delayed", "late delivery",
        "poor quality", "unhelpful"
    ]

    if any(word in text for word in critical_keywords):
        return "Critical"

    if any(word in text for word in high_keywords):
        return "High"

    if any(word in text for word in medium_keywords):
        return "Medium"

    return "Low"


if __name__ == "__main__":
    example = (
        "My laptop arrived damaged and "
        "customer support did not respond."
    )

    print("Complaint:", example)
    print("Issues:", detect_issue(example))
    print("Priority:", predict_priority(example))
