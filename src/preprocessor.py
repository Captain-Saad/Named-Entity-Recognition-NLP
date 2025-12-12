"""
Text preprocessing and tokenization module for NER
"""
import re
import nltk
from typing import List, Tuple

class TextPreprocessor:
    """
    Handles text preprocessing and tokenization
    """
    
    def __init__(self):
        """Initialize the preprocessor and download required NLTK data"""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger', quiet=True)
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words
        
        Args:
            text: Input text string
            
        Returns:
            List of tokens
        """
        # Use NLTK word tokenizer
        tokens = nltk.word_tokenize(text)
        return tokens
    
    def sentence_tokenize(self, text: str) -> List[str]:
        """
        Split text into sentences
        
        Args:
            text: Input text string
            
        Returns:
            List of sentences
        """
        sentences = nltk.sent_tokenize(text)
        return sentences
    
    def get_pos_tags(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """
        Get Part-of-Speech tags for tokens
        
        Args:
            tokens: List of word tokens
            
        Returns:
            List of (token, pos_tag) tuples
        """
        pos_tags = nltk.pos_tag(tokens)
        return pos_tags
    
    def clean_text(self, text: str) -> str:
        """
        Basic text cleaning
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text
    
    def preprocess_document(self, text: str) -> List[List[Tuple[str, str]]]:
        """
        Full preprocessing pipeline: clean, tokenize, and POS tag
        
        Args:
            text: Input document text
            
        Returns:
            List of sentences, where each sentence is a list of (token, pos_tag) tuples
        """
        # Clean text
        text = self.clean_text(text)
        
        # Split into sentences
        sentences = self.sentence_tokenize(text)
        
        # Tokenize and POS tag each sentence
        processed_sentences = []
        for sentence in sentences:
            tokens = self.tokenize(sentence)
            pos_tags = self.get_pos_tags(tokens)
            processed_sentences.append(pos_tags)
        
        return processed_sentences


if __name__ == "__main__":
    # Test the preprocessor
    preprocessor = TextPreprocessor()
    
    sample_text = """
    Apple Inc. is an American multinational technology company headquartered in Cupertino, California.
    Steve Jobs founded Apple in 1976. The company now operates in New York and London.
    """
    
    print("Sample Text:")
    print(sample_text)
    print("\n" + "="*50 + "\n")
    
    # Test tokenization
    tokens = preprocessor.tokenize(sample_text)
    print(f"Tokens: {tokens[:10]}...")
    
    # Test sentence tokenization
    sentences = preprocessor.sentence_tokenize(sample_text)
    print(f"\nSentences: {len(sentences)} sentences found")
    
    # Test full preprocessing
    processed = preprocessor.preprocess_document(sample_text)
    print(f"\nProcessed sentences: {len(processed)}")
    print(f"First sentence tokens with POS: {processed[0][:5]}...")