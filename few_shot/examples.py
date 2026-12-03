EXAMPLES = [
    ("Something is wrong with my thing, please fix.", "Other", "Low"),                                   # vague
    ("The dashboard felt slow today, and my invoice total looks higher than my plan price.", "Billing", "Medium"),  # multi-issue -> main issue
    ("Wow, third time the delivery guy leaves my parcel in the rain. Fantastic service.", "Shipping", "Medium"),   # sarcasm
    ("Loved the new update! Could you make the export button easier to find?", "Feature Request", "Low"),        # praise + request
    ("I got a password reset email I never asked for. Should I be worried?", "Account", "Medium"),               # security, no confirmed breach
]

# Extra pool used only by the bonus (embedding-similarity) script
EXAMPLE_POOL = EXAMPLES + [
    ("My card was charged but the invoice shows a different amount.", "Billing", "Medium"),
    ("The mobile app freezes on the login screen and I can't use the product at all.", "Technical", "High"),
    ("My package says delivered but nothing is at my door.", "Shipping", "High"),
    ("How do I update my phone number in my profile?", "Account", "Low"),
    ("Would you consider adding a weekly summary email?", "Feature Request", "Low"),
]
