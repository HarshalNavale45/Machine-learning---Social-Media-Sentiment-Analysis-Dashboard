import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

# Create directories if they don't exist
os.makedirs('data', exist_ok=True)

def generate_synthetic_data(num_samples=3000):
    """
    Generates a realistic synthetic social media dataset for sentiment analysis.
    This is useful for building a proof-of-concept without needing actual API access.
    """
    platforms = ['Twitter', 'Reddit', 'Instagram', 'Facebook']
    
    # Pre-defined templates for positive, negative, and neutral sentiment
    positive_templates = [
        "Absolutely love the new {} update! Best thing ever.",
        "The customer service from {} was outstanding today. Very happy!",
        "Highly recommend {}, it completely changed my workflow.",
        "Just received my order. The quality is amazing! 🌟",
        "Wow, the new features are incredible. Great job team!",
        "I'm so impressed with how fast the delivery was. 10/10.",
        "Can't get enough of this product. I use it every single day."
    ]
    
    negative_templates = [
        "Terrible experience with {}... I want a refund.",
        "Why is the app always crashing? Fix your servers!",
        "Worst customer support ever. I waited 2 hours on hold.",
        "Do not buy from them. Complete scam and horrible quality.",
        "I am so frustrated with this new update. It ruined everything.",
        "My package never arrived and they refuse to help. 😡",
        "Overpriced and underdelivers. Extremely disappointed."
    ]
    
    neutral_templates = [
        "Just installed the new update. Let's see how it goes.",
        "Does anyone know how to reset the password?",
        "The product arrived today. Standard packaging.",
        "I have been using it for a week. It's okay, nothing special.",
        "Where can I find the user manual for this?",
        "Customer service is available from 9 AM to 5 PM.",
        "The new store opens tomorrow downtown."
    ]

    entities = ["App", "BrandX", "Service", "Update", "Product", "Support"]

    data = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90) # Last 3 months of data

    print("Generating synthetic social media data...")
    for _ in range(num_samples):
        sentiment = random.choices(['Positive', 'Negative', 'Neutral'], weights=[0.4, 0.3, 0.3])[0]
        
        if sentiment == 'Positive':
            text = random.choice(positive_templates).format(random.choice(entities))
        elif sentiment == 'Negative':
            text = random.choice(negative_templates).format(random.choice(entities))
        else:
            text = random.choice(neutral_templates).format(random.choice(entities))
            
        # Add some random noise/hashtags
        if random.random() > 0.5:
            text += f" #{random.choice(['review', 'tech', 'feedback', 'update', 'customerservice'])}"
            
        platform = random.choice(platforms)
        
        # Engagement metrics vary by platform
        if platform == 'Twitter':
            likes = random.randint(0, 500)
            retweets = random.randint(0, 100)
        elif platform == 'Instagram':
            likes = random.randint(50, 5000)
            retweets = 0 # No retweets on IG, maybe shares but we'll use retweets column as 0
        else:
            likes = random.randint(0, 1000)
            retweets = random.randint(0, 50)
            
        # Random date within the last 90 days
        random_days = random.randint(0, 90)
        post_date = end_date - timedelta(days=random_days)
        
        data.append({
            'Date': post_date.strftime("%Y-%m-%d"),
            'Platform': platform,
            'Text': text,
            'Likes': likes,
            'Retweets/Shares': retweets,
            'Sentiment': sentiment
        })
        
    df = pd.DataFrame(data)
    
    # Sort by date
    df = df.sort_values(by='Date')
    
    # Save to CSV
    output_path = 'data/social_media_data.csv'
    df.to_csv(output_path, index=False)
    print(f"Successfully generated {num_samples} records and saved to {output_path}")
    
if __name__ == "__main__":
    generate_synthetic_data(5000) # Generate 5000 records for robust dashboard visualsl
