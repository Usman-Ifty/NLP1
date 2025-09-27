#!/usr/bin/env python3
"""
Simple script to process the sample dataset and create pairs.jsonl
This works around the disk space issues by using only essential packages
"""

import os
import json
import re

def normalize_urdu(text):
    """Basic Urdu normalization"""
    if not isinstance(text, str):
        return ""
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_sample_dataset():
    """Process the sample dataset files"""
    
    # Paths
    sample_dir = "data/raw/rekhta/urdu_ghazals_rekhta-main/urdu_ghazals_rekhta-main/sample_dataset"
    output_file = "data/processed/pairs.jsonl"
    
    # Create output directory
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Find Urdu and English files
    urdu_files = []
    english_files = []
    
    for file in os.listdir(sample_dir):
        if file.startswith("ur-"):
            urdu_files.append(os.path.join(sample_dir, file))
        elif file == "english_transliteration":
            english_files.append(os.path.join(sample_dir, file))
    
    print(f"Found {len(urdu_files)} Urdu files and {len(english_files)} English files")
    
    # Read Urdu text
    urdu_text = ""
    for urdu_file in urdu_files:
        with open(urdu_file, 'r', encoding='utf-8') as f:
            urdu_text += f.read()
    
    # Read English transliteration
    english_text = ""
    for eng_file in english_files:
        with open(eng_file, 'r', encoding='utf-8') as f:
            english_text += f.read()
    
    # Split into lines and create pairs
    urdu_lines = [line.strip() for line in urdu_text.split('\n') if line.strip()]
    english_lines = [line.strip() for line in english_text.split('\n') if line.strip()]
    
    print(f"Found {len(urdu_lines)} Urdu lines and {len(english_lines)} English lines")
    
    # Create pairs
    pairs = []
    min_len = min(len(urdu_lines), len(english_lines))
    
    for i in range(min_len):
        urdu_line = normalize_urdu(urdu_lines[i])
        english_line = english_lines[i].strip()
        
        if urdu_line and english_line:
            pairs.append({
                "src": urdu_line,
                "tgt": english_line
            })
    
    # Write to JSONL
    with open(output_file, 'w', encoding='utf-8') as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')
    
    print(f"Created {len(pairs)} pairs in {output_file}")
    return len(pairs)

if __name__ == "__main__":
    process_sample_dataset()
