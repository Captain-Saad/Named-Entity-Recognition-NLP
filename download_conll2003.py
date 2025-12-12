"""
COMPLETE KAGGLE CoNLL-2003 CONVERTER
Converts the downloaded Kaggle files to your CRF format
"""

import os

def convert_conll_format(input_file, output_file, max_sentences=None):
    """
    Convert Kaggle CoNLL-2003 format to CRF format
    
    Input format (4 columns):  TOKEN POS CHUNK NER
    Output format (3 columns): TOKEN POS NER
    
    Args:
        input_file: Path to Kaggle CoNLL file
        output_file: Path to save converted file
        max_sentences: Maximum sentences to convert (None = all)
    
    Returns:
        Number of sentences and tokens converted
    """
    
    print(f"\n📝 Converting: {os.path.basename(input_file)}")
    print(f"   Output: {output_file}")
    
    sentences_count = 0
    tokens_count = 0
    current_sentence = []
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(input_file, 'r', encoding='utf-8', errors='ignore') as f_in:
        with open(output_file, 'w', encoding='utf-8') as f_out:
            
            for line in f_in:
                line = line.strip()
                
                # Skip -DOCSTART- markers
                if line.startswith('-DOCSTART-'):
                    continue
                
                # Empty line = sentence boundary
                if not line:
                    if current_sentence:
                        # Write the sentence
                        for token_line in current_sentence:
                            f_out.write(token_line + '\n')
                        f_out.write('\n')
                        
                        sentences_count += 1
                        current_sentence = []
                        
                        # Check if we've reached max sentences
                        if max_sentences and sentences_count >= max_sentences:
                            break
                    continue
                
                # Parse the line (4 columns: TOKEN POS CHUNK NER)
                parts = line.split()
                
                if len(parts) >= 4:
                    token = parts[0]
                    pos = parts[1]
                    # Skip chunk column (parts[2])
                    ner = parts[3]
                    
                    # Write in CRF format (3 columns: TOKEN POS NER)
                    current_sentence.append(f"{token} {pos} {ner}")
                    tokens_count += 1
    
    print(f"   ✅ {sentences_count:,} sentences, {tokens_count:,} tokens")
    return sentences_count, tokens_count


def main():
    """
    Main conversion function
    """
    
    print("=" * 70)
    print("🎯 KAGGLE CoNLL-2003 CONVERTER")
    print("=" * 70)
    print("\nConverting Kaggle format (4 columns) to CRF format (3 columns)")
    print()
    
    # Check if Kaggle files exist in expected locations
    possible_locations = [
        ".",  # Current directory
        "conll_kaggle",  # Subdirectory
        "data/raw",  # Raw data directory
    ]
    
    train_file = None
    test_file = None
    valid_file = None
    
    # Search for files
    for location in possible_locations:
        train_path = os.path.join(location, "train.txt")
        test_path = os.path.join(location, "test.txt")
        valid_path = os.path.join(location, "valid.txt")
        
        if os.path.exists(train_path):
            train_file = train_path
        if os.path.exists(test_path):
            test_file = test_path
        if os.path.exists(valid_path):
            valid_file = valid_path
    
    if not train_file or not test_file:
        print("❌ ERROR: Could not find train.txt or test.txt")
        print()
        print("Please make sure you have:")
        print("  - train.txt")
        print("  - test.txt")
        print("  - valid.txt (optional)")
        print()
        print("In one of these locations:")
        print("  - Current directory")
        print("  - conll_kaggle/")
        print("  - data/raw/")
        print()
        return False
    
    print(f"✅ Found CoNLL-2003 files:")
    print(f"   Train: {train_file}")
    print(f"   Test: {test_file}")
    if valid_file:
        print(f"   Valid: {valid_file}")
    print()
    
    # Ask user for dataset size
    print("Select dataset size:")
    print("  1. Small (500 train, 100 test) - Quick, ~2 min training")
    print("  2. Medium (2000 train, 400 test) - Balanced, ~5 min training")
    print("  3. Large (5000 train, 1000 test) - Better, ~10 min training")
    print("  4. Full dataset (~14k train, ~3k test) - Best, ~15 min training")
    print()
    
    choice = input("Enter choice (1-4) or press Enter for Medium [2]: ").strip()
    
    if choice == "1":
        train_size = 500
        test_size = 100
        print("📦 Selected: Small dataset")
    elif choice == "3":
        train_size = 5000
        test_size = 1000
        print("📦 Selected: Large dataset")
    elif choice == "4":
        train_size = None
        test_size = None
        print("📦 Selected: Full dataset")
    else:  # Default or "2"
        train_size = 2000
        test_size = 400
        print("📦 Selected: Medium dataset")
    
    print()
    print("-" * 70)
    print("Converting files...")
    print("-" * 70)
    
    # Convert training data
    train_count, train_tokens = convert_conll_format(
        train_file,
        'data/annotated/train.txt',
        max_sentences=train_size
    )
    
    # Convert test data
    test_count, test_tokens = convert_conll_format(
        test_file,
        'data/annotated/test.txt',
        max_sentences=test_size
    )
    
    # Convert validation data if available (optional)
    if valid_file and os.path.exists(valid_file):
        valid_count, valid_tokens = convert_conll_format(
            valid_file,
            'data/annotated/valid.txt',
            max_sentences=200 if test_size else None
        )
    
    # Show statistics
    print()
    print("=" * 70)
    print("✅ CONVERSION SUCCESSFUL!")
    print("=" * 70)
    print()
    print("📊 Dataset Statistics:")
    print(f"   Training:   {train_count:>6,} sentences, {train_tokens:>7,} tokens")
    print(f"   Test:       {test_count:>6,} sentences, {test_tokens:>7,} tokens")
    print(f"   Total:      {train_count+test_count:>6,} sentences, {train_tokens+test_tokens:>7,} tokens")
    print()
    print("📁 Files created:")
    print("   ✓ data/annotated/train.txt")
    print("   ✓ data/annotated/test.txt")
    print()
    print("🎯 Entity types: PER, ORG, LOC, MISC")
    print()
    print("🚀 Next step: python train.py")
    print()
    print("💡 Expected performance:")
    if train_size and train_size <= 500:
        print("   F1-Score: ~85-87%")
    elif train_size and train_size <= 2000:
        print("   F1-Score: ~88-90%")
    elif train_size and train_size <= 5000:
        print("   F1-Score: ~90-91%")
    else:
        print("   F1-Score: ~91-93% (Industry benchmark!)")
    print()
    print("=" * 70)
    
    return True


if __name__ == "__main__":
    print()
    main()
    print()