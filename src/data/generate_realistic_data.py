import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Realistic merchant/description mappings for each category
CATEGORY_PATTERNS = {
    "Food & Drink": [
        ("Starbucks", ["Coffee and pastry", "Morning coffee", "Latte and sandwich", "Cappuccino"]),
        ("McDonald's", ["Lunch meal", "Breakfast combo", "Happy meal", "Burger and fries"]),
        ("Subway", ["Footlong sub", "6-inch sandwich", "Salad bowl", "Daily special"]),
        ("Pizza Hut", ["Large pizza", "Medium pizza delivery", "Wings and pizza", "Pasta meal"]),
        ("Whole Foods", ["Groceries", "Organic produce", "Weekly shopping", "Fresh vegetables"]),
        ("Chipotle", ["Burrito bowl", "Tacos", "Quesadilla", "Lunch special"]),
        ("Dunkin Donuts", ["Coffee and donuts", "Breakfast sandwich", "Morning coffee"]),
    ],
    "Shopping": [
        ("Amazon", ["Online purchase", "Electronics", "Books and supplies", "Household items"]),
        ("Walmart", ["Household items", "Clothing", "General shopping", "Grocery shopping"]),
        ("Target", ["Home decor", "Clothing purchase", "Weekly shopping", "Electronics"]),
        ("Best Buy", ["Laptop", "Headphones", "Electronics purchase", "Gaming console"]),
        ("Zara", ["Clothing", "Jeans and shirt", "Winter jacket", "Fashion items"]),
        ("IKEA", ["Furniture", "Home decor", "Kitchen items", "Bedroom furniture"]),
        ("H&M", ["Clothing", "Shoes", "Accessories", "Fashion purchase"]),
    ],
    "Utilities": [
        ("Electric Company", ["Electricity bill", "Monthly electric bill", "Power bill"]),
        ("Water Department", ["Water bill", "Monthly water charge", "Utility payment"]),
        ("Gas Company", ["Gas bill", "Natural gas charge", "Monthly gas"]),
        ("Internet Provider", ["Internet bill", "Broadband service", "Monthly internet"]),
        ("Phone Company", ["Mobile bill", "Phone service", "Monthly plan"]),
    ],
    "Travel": [
        ("Uber", ["Ride to airport", "City ride", "Commute", "Cab service"]),
        ("Lyft", ["Ride share", "Trip to downtown", "Evening ride"]),
        ("Delta Airlines", ["Flight ticket", "Airfare", "Domestic flight", "International flight"]),
        ("United Airlines", ["Flight booking", "Round trip ticket", "Air travel"]),
        ("Hilton Hotel", ["Hotel stay", "Weekend hotel", "Business trip accommodation"]),
        ("Airbnb", ["Vacation rental", "Weekend getaway", "Short-term rental"]),
        ("Shell Gas", ["Gasoline", "Gas fill-up", "Fuel", "Car gas"]),
        ("Chevron", ["Fuel purchase", "Gas station", "Fill up tank"]),
    ],
    "Health & Fitness": [
        ("CVS Pharmacy", ["Prescription", "Medicine", "Healthcare items", "Pharmacy purchase"]),
        ("Walgreens", ["Medications", "Health products", "Prescription refill"]),
        ("LA Fitness", ["Gym membership", "Monthly gym fee", "Fitness subscription"]),
        ("24 Hour Fitness", ["Workout membership", "Gym fee", "Fitness center"]),
        ("Dr Smith Clinic", ["Doctor visit", "Medical consultation", "Check-up"]),
        ("LabCorp", ["Lab tests", "Blood work", "Medical tests"]),
    ],
    "Entertainment": [
        ("Netflix", ["Monthly subscription", "Streaming service", "Entertainment"]),
        ("Spotify", ["Music subscription", "Premium plan", "Streaming"]),
        ("AMC Theaters", ["Movie tickets", "Cinema", "Film screening"]),
        ("Regal Cinemas", ["Movie night", "Film tickets", "Theater"]),
        ("Steam", ["Video game", "Gaming purchase", "Game download"]),
        ("PlayStation", ["Game purchase", "Online gaming", "Gaming subscription"]),
        ("Disney+", ["Streaming subscription", "Entertainment service"]),
    ],
    "Rent": [
        ("Property Management", ["Monthly rent", "Apartment rent", "Housing payment"]),
        ("Landlord Payment", ["Rent payment", "Monthly lease", "Rental fee"]),
        ("Real Estate Co", ["Rent", "Lease payment", "Monthly housing"]),
    ],
    "Salary": [
        ("TechCorp Inc", ["Salary deposit", "Monthly salary", "Paycheck"]),
        ("ABC Company", ["Payroll", "Monthly income", "Salary credit"]),
        ("XYZ Corporation", ["Wages", "Bi-weekly pay", "Income"]),
    ],
    "Investment": [
        ("Stock Dividend", ["Dividend payment", "Stock earnings", "Investment return"]),
        ("Mutual Fund", ["Fund distribution", "Investment income", "Returns"]),
        ("Bonds Interest", ["Interest payment", "Bond yield", "Investment earning"]),
        ("Cryptocurrency", ["Crypto gains", "Digital asset sale", "Trading profit"]),
    ],
    "Other": [
        ("Gift Card", ["Gift purchase", "Present", "Card reload"]),
        ("Charity Donation", ["Donation", "Charitable giving", "Contribution"]),
        ("ATM Withdrawal", ["Cash withdrawal", "ATM", "Cash"]),
        ("Bank Fee", ["Service charge", "Monthly fee", "Banking fee"]),
    ],
}

def generate_realistic_data(num_samples=2000):
    np.random.seed(42)
    random.seed(42)
    
    data = []
    start_date = datetime(2020, 1, 1)
    
    for _ in range(num_samples):
        # Random date
        days_offset = random.randint(0, 730)  # ~2 years
        date = start_date + timedelta(days=days_offset)
        
        # Random category
        category = random.choice(list(CATEGORY_PATTERNS.keys()))
        
        # Get merchant and description for this category
        merchant, descriptions = random.choice(CATEGORY_PATTERNS[category])
        description = random.choice(descriptions)
        
        # Determine type based on category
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
            elif category in ["Health & Fitness", "Entertainment"]:
                amount = round(random.uniform(10, 300), 2)
            else:
                amount = round(random.uniform(10, 500), 2)
        
        # Combine merchant and description
        full_description = f"{merchant} - {description}"
        
        data.append({
            "Date": date.strftime("%Y-%m-%d"),
            "Transaction Description": full_description,
            "Category": category,
            "Amount": amount,
            "Type": trans_type
        })
    
    df = pd.DataFrame(data)
    
    # Save to processed folder
    output_path = "data/processed/Personal_Finance_Dataset_Realistic.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated {num_samples} realistic transactions to {output_path}")
    print(f"\nCategory distribution:")
    print(df['Category'].value_counts())
    
    return df

if __name__ == "__main__":
    generate_realistic_data(2000)
