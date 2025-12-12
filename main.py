"""
Main application for Named Entity Recognition
Interactive interface for extracting entities from text
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.ner_model import NERModel, NERPredictor
import argparse


def format_entities_output(entities: dict) -> str:
    """
    Format extracted entities for display
    
    Args:
        entities: Dictionary mapping entity types to lists of entities
        
    Returns:
        Formatted string
    """
    if not entities:
        return "No entities found."
    
    output = []
    output.append("\nExtracted Entities:")
    output.append("=" * 50)
    
    for entity_type, entity_list in sorted(entities.items()):
        output.append(f"\n{entity_type}:")
        for entity in entity_list:
            output.append(f"  - {entity}")
    
    return "\n".join(output)


def format_tagged_output(predictions: list) -> str:
    """
    Format token-level predictions for display
    
    Args:
        predictions: List of (token, tag) tuples
        
    Returns:
        Formatted string
    """
    output = []
    output.append("\nToken-Level Predictions:")
    output.append("=" * 50)
    
    for token, tag in predictions:
        output.append(f"{token:20s} -> {tag}")
    
    return "\n".join(output)


def interactive_mode(predictor: NERPredictor):
    """
    Interactive mode for entity extraction
    
    Args:
        predictor: NER predictor instance
    """
    print("\n" + "="*70)
    print("NAMED ENTITY RECOGNITION - INTERACTIVE MODE")
    print("="*70)
    print("\nEnter text to extract entities. Type 'quit' or 'exit' to stop.")
    print("Type 'file:path/to/file.txt' to process a file.")
    print("-"*70)
    
    while True:
        print("\nEnter text:")
        user_input = input("> ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        # Check if input is a file path
        if user_input.startswith('file:'):
            filepath = user_input[5:].strip()
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read()
                print(f"\nProcessing file: {filepath}")
            except FileNotFoundError:
                print(f"Error: File not found: {filepath}")
                continue
            except Exception as e:
                print(f"Error reading file: {e}")
                continue
        else:
            text = user_input
        
        # Extract entities
        try:
            entities = predictor.extract_entities(text)
            print(format_entities_output(entities))
            
            # Ask if user wants detailed output
            show_details = input("\nShow token-level predictions? (y/n): ").strip().lower()
            if show_details == 'y':
                predictions = predictor.predict_text(text)
                print(format_tagged_output(predictions))
        
        except Exception as e:
            print(f"Error during prediction: {e}")


def process_text(text: str, predictor: NERPredictor, show_details: bool = False):
    """
    Process a single text input
    
    Args:
        text: Input text
        predictor: NER predictor instance
        show_details: Whether to show token-level predictions
    """
    print("\n" + "="*70)
    print("INPUT TEXT")
    print("="*70)
    print(text)
    
    # Extract entities
    entities = predictor.extract_entities(text)
    print(format_entities_output(entities))
    
    if show_details:
        predictions = predictor.predict_text(text)
        print(format_tagged_output(predictions))


def process_file(filepath: str, predictor: NERPredictor, show_details: bool = False):
    """
    Process a text file
    
    Args:
        filepath: Path to input file
        predictor: NER predictor instance
        show_details: Whether to show token-level predictions
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"\nProcessing file: {filepath}")
        process_text(text, predictor, show_details)
    
    except FileNotFoundError:
        print(f"Error: File not found: {filepath}")
    except Exception as e:
        print(f"Error reading file: {e}")


def main():
    parser = argparse.ArgumentParser(description='Named Entity Recognition Application')
    parser.add_argument('--model', type=str, default='models/trained_model.pkl',
                       help='Path to trained model file')
    parser.add_argument('--text', type=str, default=None,
                       help='Text to process (optional)')
    parser.add_argument('--file', type=str, default=None,
                       help='File to process (optional)')
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--details', action='store_true',
                       help='Show token-level predictions')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("\nPlease train a model first using: python train.py")
        return
    
    # Load model and initialize components
    print("Loading model and initializing components...")
    preprocessor = TextPreprocessor()
    feature_extractor = FeatureExtractor()
    model = NERModel()
    model.load_model(args.model)
    
    predictor = NERPredictor(model, preprocessor, feature_extractor)
    
    print("Model loaded successfully!")
    print(f"Model info: {model.get_model_info()}")
    
    # Process based on mode
    if args.interactive or (not args.text and not args.file):
        interactive_mode(predictor)
    elif args.text:
        process_text(args.text, predictor, args.details)
    elif args.file:
        process_file(args.file, predictor, args.details)


if __name__ == "__main__":
    # Default behavior if no arguments
    if len(sys.argv) == 1:
        print("\n" + "="*70)
        print("NAMED ENTITY RECOGNITION SYSTEM")
        print("="*70)
        print("\nNo arguments provided. Starting with sample demonstration...")
        
        # Check if model exists
        model_path = 'models/trained_model.pkl'
        if not os.path.exists(model_path):
            print("\nNo trained model found. Please train a model first:")
            print("  python train.py")
            print("\nOr use the default training:")
            print("  python train.py (without arguments to use sample data)")
            sys.exit(1)
        
        # Load model
        preprocessor = TextPreprocessor()
        feature_extractor = FeatureExtractor()
        model = NERModel()
        model.load_model(model_path)
        
        predictor = NERPredictor(model, preprocessor, feature_extractor)
        
        # Demo text
        demo_text = """
        Apple Inc. is headquartered in Cupertino, California. 
        Steve Jobs and Steve Wozniak founded the company in 1976.
        Microsoft Corporation, led by Satya Nadella, is based in Redmond, Washington.
        The United Nations is located in New York City.
        """
        
        print("\nDemo Text:")
        print(demo_text)
        
        entities = predictor.extract_entities(demo_text)
        print(format_entities_output(entities))
        
        print("\n" + "="*70)
        print("For interactive mode, run: python main.py --interactive")
        print("For help, run: python main.py --help")
        print("="*70)
    else:
        main()