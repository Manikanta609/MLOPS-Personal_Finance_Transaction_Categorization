import pandas as pd
import numpy as np
from faker import Faker
import random
import yaml
import os
from datetime import datetime, timedelta

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def generate_data():
    config = load_config()
    num_samples = config["data"]["num_samples"]
    categories = config["categories"]
    output_path = config["paths"]["data_raw"]
    
    fake = Faker()
    data = []
    
    payment_methods = ["UPI", "Credit Card", "Debit Card", "Cash", "NetBanking"]
    
    print(f"Generating {num_samples} transactions...")
    
    for _ in range(num_samples):
        date = fake.date_between(start_date="-1y", end_date="today")
        amount = round(random.uniform(10, 5000), 2)
        category = random.choice(categories)
        
        # Make description and merchant somewhat relevant to category
        if category == "Food":
            merchant = fake.company() + " Foods"
            description = random.choice(["Lunch", "Dinner", "Groceries", "Snacks", "Restaurant bill"])
        elif category == "Travel":
            merchant = random.choice(["Uber", "Ola", "IndiGo", "Indian Railways", "Shell Station"])
            description = random.choice(["Cab ride", "Flight ticket", "Train booking", "Fuel"])
        elif category == "Shopping":
            merchant = random.choice(["Amazon", "Flipkart", "Myntra", "Zara", "H&M"])
            description = random.choice(["Clothes", "Electronics", "Home decor", "Gifts"])
        elif category == "Bills":
            merchant = random.choice(["Electricity Board", "Water Dept", "Airtel", "Jio", "Netflix"])
            description = random.choice(["Electricity bill", "Water bill", "Phone recharge", "Subscription"])
        elif category == "Healthcare":
            merchant = random.choice(["Apollo Pharmacy", "Max Hospital", "Dr. Smith Clinic"])
            description = random.choice(["Medicines", "Consultation fee", "Lab tests"])
        elif category == "Entertainment":
            merchant = random.choice(["PVR Cinemas", "BookMyShow", "Wonderla"])
            description = random.choice(["Movie tickets", "Theme park", "Concert"])
        else:
            merchant = fake.company()
            description = fake.sentence(nb_words=3)
            
        data.append({
            "transaction_id": fake.uuid4(),
            "date": date,
            "amount": amount,
            "merchant": merchant,
            "description": description,
            "payment_method": random.choice(payment_methods),
            "city": fake.city(),
            "category": category
        })
        
    df = pd.DataFrame(data)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {num_samples} samples to {output_path}")

if __name__ == "__main__":
    generate_data()
