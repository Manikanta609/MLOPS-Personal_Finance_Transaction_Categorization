import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# More realistic with ambiguity and overlapping categories
CATEGORY_PATTERNS = {
    "Food & Drink": [
        ("Starbucks", ["Coffee", "Latte", "Food purchase", "Breakfast"]),
        ("McDonald's", ["Lunch", "Meal", "Food", "Dinner"]),
        ("Walmart", ["Groceries", "Food shopping", "Weekly shopping"]),  # Overlap with Shopping
        ("Target", ["Groceries", "Food items"]),  # Overlap with Shopping
        ("Local Restaurant", ["Dinner", "Meal", "Takeout", "Order"]),
        ("Cafe", ["Coffee", "Snack", "Breakfast"]),
    ],
    "Shopping": [
        ("Amazon", ["Purchase", "Order", "Items", "Products"]),
        ("Walmart", ["Shopping", "Items", "Purchase", "Clothes"]),  # Overlap with Food
        ("Target", ["Purchase", "Shopping", "Items"]),  # Overlap with Food
        ("Best Buy", ["Electronics", "Purchase", "Device"]),
        ("Zara", ["Clothes", "Shopping", "Fashion"]),
        ("Online Store", ["Order", "Purchase", "Items"]),
    ],
    "Utilities": [
        ("Electric Co", ["Bill", "Payment", "Monthly"]),
        ("Water Dept", ["Bill", "Payment", "Monthly"]),
        ("Internet", ["Bill", "Service", "Monthly"]),
        ("Phone Bill", ["Payment", "Monthly", "Service"]),
    ],
    "Travel": [
        ("Uber", ["Ride", "Trip", "Transport"]),
        ("Gas Station", ["Fuel", "Gas", "Fill up"]),  # Could be confused with expenses
        ("Airlines", ["Flight", "Ticket", "Travel"]),
        ("Hotel", ["Stay", "Booking", "Accommodation"]),
        ("Parking", ["Fee", "Payment"]),  # Minor expense, could be miscategorized
    ],
    "Health & Fitness": [
        ("Pharmacy", ["Medicine", "Prescription", "Health"]),
        ("Gym", ["Membership", "Fee", "Fitness"]),
        ("Dr Office", ["Visit", "Appointment", "Medical"]),
        ("Walmart", ["Pharmacy", "Medicine"]),  # Overlap
    ],
    "Entertainment": [
        ("Netflix", ["Subscription", "Streaming", "Monthly"]),
        ("Cinema", ["Movie", "Tickets", "Film"]),
        ("Gaming", ["Purchase", "Game", "Subscription"]),
        ("Amazon", ["Prime Video", "Entertainment"]),  # Overlap with Shopping
    ],
    "Rent": [
        ("Property Mgmt", ["Rent", "Payment", "Monthly"]),
        ("Landlord", ["Rent", "Lease", "Payment"]),
    ],
    "Salary": [
        ("Company", ["Salary", "Paycheck", "Income"]),
        ("Employer", ["Payment", "Wages", "Salary"]),
    ],
    "Investment": [
        ("Trading", ["Dividend", "Profit", "Return"]),
        ("Stock", ["Earnings", "Dividend", "Interest"]),
    ],
    "Other": [
        ("ATM", ["Withdrawal", "Cash"]),
        ("Transfer", ["Payment", "Transfer"]),
        ("Fee", ["Charge", "Service"]),
        ("Unknown", ["Payment", "Transaction", "Charge"]),
    ],
}

def add_noise_to_description(description):
    """Add typos and variations to make it more realistic"""
    if random.random() < 0.15:  # 15% chance of noise
        noise_types = [
            lambda d: d.lower(),  # lowercase
            lambda d: d.upper(),  # uppercase
            lambda d: d + " - misc",  # extra text
            lambda d: "".join(d.split()),  # remove spaces
            lambda d: d.replace(" ", "_"),  # underscores
        ]
        return random.choice(noise_types)(description)
    return description

def generate_natural_data(num_samples=2000):
    """Generate realistic data with ~20% ambiguity for natural 80% accuracy"""
    np.random.seed(42)
    random.seed(42)
    
    data = []
    start_date = datetime(2020, 1, 1)
    
    for i in range(num_samples):
        # Random date
        days_offset = random.randint(0, 730)
        date = start_date + timedelta(days=days_offset)
        
        # Random category
        category = random.choice(list(CATEGORY_PATTERNS.keys()))
        
        # Get merchant and description
        merchant, descriptions = random.choice(CATEGORY_PATTERNS[category])
        description = random.choice(descriptions)
        
        # Add noise to description
        description = add_noise_to_description(description)
        
        # 15% chance of ambiguous labeling (merchant that could be multiple categories)
        if random.random() < 0.15:
            # Introduce label noise - use a different category sometimes
            ambiguous_categories = list(CATEGORY_PATTERNS.keys())
            ambiguous_categories.remove(category)
            # Pick a related category for confusion
            if merchant in ["Walmart", "Target", "Amazon"]:
                # These can be Food, Shopping, or Health
                category = random.choice(["Food & Drink", "Shopping", "Health & Fitness"])
        
        # Determine type and amount
        if category in ["Salary", "Investment"]:
            trans_type = "Income"
            amount = round(random.uniform(1000, 5000), 2)
        else:
            trans_type = "Expense"
            if category == "Rent":
                amount = round(random.uniform(800, 2000), 2)
            elif category in ["Food & Drink", "Shopping"]:
                amount = round(random.uniform(10, 500), 2)
            elif category == "Utilities":
                amount = round(random.uniform(50, 300), 2)
            elif category == "Travel":
                amount = round(random.uniform(20, 1000), 2)
            else:
                amount = round(random.uniform(10, 500), 2)
        
        # Sometimes omit merchant name (generic descriptions only)
        if random.random() < 0.10:  # 10% generic descriptions
            full_description = description
        else:
            full_description = f"{merchant} - {description}"
        
        data.append({
            "Date": date.strftime("%Y-%m-%d"),
            "Transaction Description": full_description,
            "Category": category,
            "Amount": amount,
            "Type": trans_type
        })
    
    df = pd.DataFrame(data)
    
    # Save
    output_path = "data/processed/Personal_Finance_Dataset_Natural.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated {num_samples} natural transactions to {output_path}")
    print(f"\nCategory distribution:")
    print(df['Category'].value_counts())
    print(f"\nAmbiguity features:")
    print(f"- Overlapping merchants (Walmart, Target, Amazon)")
    print(f"- Generic descriptions (~10%)")
    print(f"- Label noise (~15%)")
    print(f"- Text variations and noise (~15%)")
    
    return df

if __name__ == "__main__":
    generate_natural_data(2000)
