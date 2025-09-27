#!/usr/bin/env python3
"""
Process the Rekhta dataset from text files to create pairs.jsonl
This handles the actual format of the dataset (text files, not CSV)
"""

import os-***0
import json
import re
from pathlib import Path

def normalize_urdu(text):
    """Basic Urdu normalization"""
    if not isinstance(text, str):
        return ""
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_rekhta_dataset():
    """Process the Rekhta dataset from text files"""
    
    # Paths
    dataset_dir = "data/raw/rekhta/urdu_ghazals_rekhta-main/urdu_ghazals_rekhta-main/dataset/extracted/dataset"
    output_file = "data/processed/pairs.jsonl"
    
    # Create output directory
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    pairs = []
    total_files = 0
    processed_files = 0
    
    # Walk through all author directories
    for author_dir in os.listdir(dataset_dir):
        author_path = os.path.join(dataset_dir, author_dir)
        if not os.path.isdir(author_path):
            continue
            
        print(f"Processing author: {author_dir}")
        
        # Check if both ur/ and en/ directories exist
        ur_dir = os.path.join(author_path, "ur")
        en_dir = os.path.join(author_path, "en")
        
        if not (os.path.exists(ur_dir) and os.path.exists(en_dir)):
            print(f"  Skipping {author_dir} - missing ur/ or en/ directory")
            continue
        
        # Get all Urdu files
        ur_files = {}
        for file in os.listdir(ur_dir):
            if not file.startswith('.'):  # Skip hidden files
                ur_files[file] = os.path.join(ur_dir, file)
        
        # Process each Urdu file
        for filename, ur_file_path in ur_files.items():
            total_files += 1
            
            # Find corresponding English file
            en_file_path = os.path.join(en_dir, filename)
            if not os.path.exists(en_file_path):
                print(f"  No English file for {filename}")
                continue
            
            try:
                # Read Urdu text
                with open(ur_file_path, 'r', encoding='utf-8') as f:
                    urdu_text = f.read()
                
                # Read English transliteration
                with open(en_file_path, 'r', encoding='utf-8') as f:
                    english_text = f.read()
                
                # Split into lines and create pairs
                urdu_lines = [line.strip() for line in urdu_text.split('\n') if line.strip()]
                english_lines = [line.strip() for line in english_text.split('\n') if line.strip()]
                
                # Create pairs for matching lines
                min_len = min(len(urdu_lines), len(english_lines))
                for i in range(min_len):
                    urdu_line = normalize_urdu(urdu_lines[i])
                    english_line = english_lines[i].strip()
                    
                    if urdu_line and english_line:
                        pairs.append({
                            "src": urdu_line,
                            "tgt": english_line
                        })
                
                processed_files += 1
                if processed_files % 10 == 0:
                    print(f"  Processed {processed_files} files, {len(pairs)} pairs so far")
                    
            except Exception as e:
                print(f"  Error processing {filename}: {e}")
                continue
    
    # Write to JSONL
    with open(output_file, 'w', encoding='utf-8') as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')
    
    print(f"\nDataset processing complete!")
    print(f"Total files found: {total_files}")
    print(f"Files processed: {processed_files}")
    print(f"Total pairs created: {len(pairs)}")
    print(f"Output saved to: {output_file}")
    
    return len(pairs)

if __name__ == "__main__":
    process_rekhta_dataset()
