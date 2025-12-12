"""
Feature extraction module for NER using traditional ML approach
"""
import re
from typing import List, Dict, Any


class FeatureExtractor:
    """
    Extract handcrafted features for Named Entity Recognition
    """
    
    def __init__(self, use_gazetteers: bool = False, gazetteer_paths: Dict[str, str] = None):
        """
        Initialize feature extractor
        
        Args:
            use_gazetteers: Whether to use gazetteer features
            gazetteer_paths: Dictionary mapping entity types to file paths
        """
        self.use_gazetteers = use_gazetteers
        self.gazetteers = {}
        
        if use_gazetteers and gazetteer_paths:
            self._load_gazetteers(gazetteer_paths)
    
    def _load_gazetteers(self, gazetteer_paths: Dict[str, str]):
        """Load gazetteer lists from files"""
        for entity_type, path in gazetteer_paths.items():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self.gazetteers[entity_type] = set(line.strip().lower() for line in f if line.strip())
            except FileNotFoundError:
                print(f"Warning: Gazetteer file not found: {path}")
                self.gazetteers[entity_type] = set()
    
    def word_shape(self, word: str) -> str:
        """
        Get the shape of a word (capitalization pattern)
        
        Examples:
            'Apple' -> 'Xxxxx'
            'USA' -> 'XXX'
            'iPhone' -> 'xXxxxx'
        """
        if len(word) == 0:
            return ''
        
        shape = []
        for char in word:
            if char.isupper():
                shape.append('X')
            elif char.islower():
                shape.append('x')
            elif char.isdigit():
                shape.append('d')
            else:
                shape.append(char)
        
        return ''.join(shape)
    
    def word_shape_short(self, word: str) -> str:
        """
        Get simplified word shape by collapsing consecutive characters
        
        Examples:
            'Apple' -> 'Xx'
            'USA' -> 'X'
        """
        shape = self.word_shape(word)
        if not shape:
            return ''
        
        # Collapse consecutive identical characters
        short_shape = [shape[0]]
        for char in shape[1:]:
            if char != short_shape[-1]:
                short_shape.append(char)
        
        return ''.join(short_shape)
    
    def extract_features(self, sentence: List[tuple], index: int) -> Dict[str, Any]:
        """
        Extract features for a token at given index in sentence
        
        Args:
            sentence: List of (token, pos_tag) tuples
            index: Index of current token
            
        Returns:
            Dictionary of features
        """
        token, pos = sentence[index]
        
        features = {
            # Word features
            'word.lower': token.lower(),
            'word.isupper': token.isupper(),
            'word.istitle': token.istitle(),
            'word.isdigit': token.isdigit(),
            'word.isalpha': token.isalpha(),
            
            # Shape features
            'word.shape': self.word_shape(token),
            'word.shape_short': self.word_shape_short(token),
            
            # Length
            'word.length': len(token),
            
            # Prefix and suffix (first 2-3 characters)
            'word.prefix2': token[:2].lower() if len(token) >= 2 else '',
            'word.prefix3': token[:3].lower() if len(token) >= 3 else '',
            'word.suffix2': token[-2:].lower() if len(token) >= 2 else '',
            'word.suffix3': token[-3:].lower() if len(token) >= 3 else '',
            
            # POS tag
            'pos': pos,
            'pos.prefix2': pos[:2] if len(pos) >= 2 else pos,
            
            # Position features
            'BOS': index == 0,  # Beginning of sentence
            'EOS': index == len(sentence) - 1,  # End of sentence
        }
        
        # Previous word features (context window)
        if index > 0:
            prev_token, prev_pos = sentence[index - 1]
            features.update({
                'prev.word.lower': prev_token.lower(),
                'prev.word.istitle': prev_token.istitle(),
                'prev.word.isupper': prev_token.isupper(),
                'prev.pos': prev_pos,
                'prev.word.shape': self.word_shape(prev_token),
            })
        else:
            features.update({
                'prev.word.lower': '',
                'prev.word.istitle': False,
                'prev.word.isupper': False,
                'prev.pos': '',
                'prev.word.shape': '',
            })
        
        # Next word features (context window)
        if index < len(sentence) - 1:
            next_token, next_pos = sentence[index + 1]
            features.update({
                'next.word.lower': next_token.lower(),
                'next.word.istitle': next_token.istitle(),
                'next.word.isupper': next_token.isupper(),
                'next.pos': next_pos,
                'next.word.shape': self.word_shape(next_token),
            })
        else:
            features.update({
                'next.word.lower': '',
                'next.word.istitle': False,
                'next.word.isupper': False,
                'next.pos': '',
                'next.word.shape': '',
            })
        
        # Gazetteer features (if enabled)
        if self.use_gazetteers:
            token_lower = token.lower()
            features.update({
                'in_person_gazetteer': token_lower in self.gazetteers.get('person', set()),
                'in_location_gazetteer': token_lower in self.gazetteers.get('location', set()),
                'in_organization_gazetteer': token_lower in self.gazetteers.get('organization', set()),
            })
        
        return features
    
    def extract_features_for_sentence(self, sentence: List[tuple]) -> List[Dict[str, Any]]:
        """
        Extract features for all tokens in a sentence
        
        Args:
            sentence: List of (token, pos_tag) tuples
            
        Returns:
            List of feature dictionaries, one per token
        """
        return [self.extract_features(sentence, i) for i in range(len(sentence))]


if __name__ == "__main__":
    # Test feature extraction
    extractor = FeatureExtractor()
    
    # Sample sentence with POS tags
    sample_sentence = [
        ('Apple', 'NNP'),
        ('Inc.', 'NNP'),
        ('is', 'VBZ'),
        ('headquartered', 'VBN'),
        ('in', 'IN'),
        ('Cupertino', 'NNP'),
        (',', ','),
        ('California', 'NNP'),
        ('.', '.')
    ]
    
    print("Sample Sentence:")
    print(sample_sentence)
    print("\n" + "="*50 + "\n")
    
    # Extract features for first token
    features = extractor.extract_features(sample_sentence, 0)
    print("Features for 'Apple':")
    for key, value in list(features.items())[:15]:
        print(f"  {key}: {value}")
    
    print("\n" + "="*50 + "\n")
    
    # Test word shape
    test_words = ['Apple', 'USA', 'iPhone', 'New York', '2024']
    print("Word Shape Examples:")
    for word in test_words:
        print(f"  '{word}' -> shape: '{extractor.word_shape(word)}', short: '{extractor.word_shape_short(word)}'")