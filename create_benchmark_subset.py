"""Create a 50-question benchmark subset with diverse question types."""

import json
import random

def create_subset():
    with open('/home/ec2-user/DMD2/data/longmemeval_s_cleaned.json') as f:
        data = json.load(f)
    
    # Group by type
    by_type = {}
    for q in data:
        qtype = q.get('question_type', 'unknown')
        if qtype not in by_type:
            by_type[qtype] = []
        by_type[qtype].append(q)
    
    # Sample proportionally to get 50 questions
    samples_per_type = {
        'single-session-user': 7,
        'single-session-assistant': 6,
        'single-session-preference': 5,
        'multi-session': 13,
        'temporal-reasoning': 13,
        'knowledge-update': 6,
    }
    
    subset = []
    random.seed(42)  # Reproducible
    
    for qtype, count in samples_per_type.items():
        if qtype in by_type:
            sampled = random.sample(by_type[qtype], min(count, len(by_type[qtype])))
            subset.extend(sampled)
            print(f"  {qtype}: {len(sampled)} questions")
    
    print(f"\nTotal: {len(subset)} questions")
    
    # Save
    with open('data/longmemeval_50.json', 'w') as f:
        json.dump(subset, f)
    
    print("Saved to data/longmemeval_50.json")

if __name__ == "__main__":
    create_subset()
