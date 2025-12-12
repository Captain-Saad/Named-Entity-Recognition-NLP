"""
Data loader for reading IOB-tagged NER training data
"""
from typing import List, Tuple
import os


class DataLoader:
    """
    Load and parse IOB-tagged NER data
    
    Expected format:
    word1 POS1 TAG1
    word2 POS2 TAG2
    
    word3 POS3 TAG3
    (blank line separates sentences)
    """
    
    def __init__(self):
        pass
    
    def load_data(self, filepath: str) -> Tuple[List[List[tuple]], List[List[str]]]:
        """
        Load IOB-tagged data from file
        
        Args:
            filepath: Path to the data file
            
        Returns:
            Tuple of (sentences, labels)
            - sentences: List of sentences, each sentence is a list of (word, pos) tuples
            - labels: List of label sequences, each is a list of IOB tags
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Data file not found: {filepath}")
        
        sentences = []
        labels = []
        
        current_sentence = []
        current_labels = []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                
                # Empty line indicates sentence boundary
                if not line:
                    if current_sentence:
                        sentences.append(current_sentence)
                        labels.append(current_labels)
                        current_sentence = []
                        current_labels = []
                    continue
                
                # Parse line: word POS TAG
                parts = line.split()
                if len(parts) >= 3:
                    word = parts[0]
                    pos = parts[1]
                    tag = parts[2]
                    
                    current_sentence.append((word, pos))
                    current_labels.append(tag)
                elif len(parts) == 2:
                    # If only word and tag (no POS)
                    word = parts[0]
                    tag = parts[1]
                    current_sentence.append((word, 'UNKNOWN'))
                    current_labels.append(tag)
        
        # Add last sentence if exists
        if current_sentence:
            sentences.append(current_sentence)
            labels.append(current_labels)
        
        return sentences, labels
    
    def save_data(self, filepath: str, sentences: List[List[tuple]], labels: List[List[str]]):
        """
        Save sentences and labels to IOB format file
        
        Args:
            filepath: Output file path
            sentences: List of sentences (list of (word, pos) tuples)
            labels: List of label sequences
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            for sentence, label_seq in zip(sentences, labels):
                for (word, pos), label in zip(sentence, label_seq):
                    f.write(f"{word} {pos} {label}\n")
                f.write("\n")  # Blank line between sentences
    
    def get_statistics(self, sentences: List[List[tuple]], labels: List[List[str]]) -> dict:
        """
        Get basic statistics about the dataset
        
        Args:
            sentences: List of sentences
            labels: List of label sequences
            
        Returns:
            Dictionary with statistics
        """
        total_sentences = len(sentences)
        total_tokens = sum(len(sent) for sent in sentences)
        
        # Count entity types
        entity_counts = {}
        for label_seq in labels:
            for label in label_seq:
                if label != 'O':
                    # Extract entity type (e.g., B-PER -> PER)
                    entity_type = label.split('-')[1] if '-' in label else label
                    entity_counts[entity_type] = entity_counts.get(entity_type, 0) + 1
        
        # Count unique labels
        unique_labels = set()
        for label_seq in labels:
            unique_labels.update(label_seq)
        
        return {
            'total_sentences': total_sentences,
            'total_tokens': total_tokens,
            'avg_tokens_per_sentence': total_tokens / total_sentences if total_sentences > 0 else 0,
            'unique_labels': sorted(unique_labels),
            'entity_counts': entity_counts
        }
    
    def create_sample_data(self, output_path: str):
        """
        Create a small sample dataset for testing
        
        Args:
            output_path: Path to save the sample data
        """
        sample_data = """Apple NNP B-ORG
Inc. NNP I-ORG
is VBZ O
an DT O
American JJ B-LOC
multinational JJ O
technology NN O
company NN O
headquartered VBN O
in IN O
Cupertino NNP B-LOC
, , O
California NNP B-LOC
. . O

Steve NNP B-PER
Jobs NNP I-PER
founded VBD O
Apple NNP B-ORG
in IN O
1976 CD O
. . O

The DT O
company NN O
now RB O
operates VBZ O
in IN O
New NNP B-LOC
York NNP I-LOC
and CC O
London NNP B-LOC
. . O

Microsoft NNP B-ORG
Corporation NNP I-ORG
was VBD O
founded VBN O
by IN O
Bill NNP B-PER
Gates NNP I-PER
and CC O
Paul NNP B-PER
Allen NNP I-PER
. . O

The DT O
United NNP B-LOC
Nations NNP I-LOC
is VBZ O
headquartered VBN O
in IN O
New NNP B-LOC
York NNP I-LOC
City NNP I-LOC
. . O
"""
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(sample_data)
        
        print(f"Sample data created at: {output_path}")


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader()
    
    # Create sample data
    sample_path = "../data/annotated/sample.txt"
    loader.create_sample_data(sample_path)
    
    # Load the sample data
    print("Loading sample data...")
    sentences, labels = loader.load_data(sample_path)
    
    print(f"\nLoaded {len(sentences)} sentences")
    print("\nFirst sentence:")
    print(f"  Tokens: {sentences[0]}")
    print(f"  Labels: {labels[0]}")
    
    # Get statistics
    stats = loader.get_statistics(sentences, labels)
    print("\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")