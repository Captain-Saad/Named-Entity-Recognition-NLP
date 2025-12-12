"""
Training script for NER model
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import DataLoader
from src.feature_extractor import FeatureExtractor
from src.ner_model import NERModel
from src.evaluator import NEREvaluator
from src.preprocessor import TextPreprocessor
import argparse


def train_ner_model(train_path: str, 
                   test_path: str = None,
                   model_save_path: str = 'models/trained_model.pkl',
                   use_gazetteers: bool = False):
    """
    Train NER model on annotated data
    
    Args:
        train_path: Path to training data file
        test_path: Path to test data file (optional)
        model_save_path: Path to save trained model
        use_gazetteers: Whether to use gazetteer features
    """
    print("="*70)
    print("TRAINING NER MODEL")
    print("="*70)
    
    # Initialize components
    print("\n1. Initializing components...")
    loader = DataLoader()
    
    gazetteer_paths = None
    if use_gazetteers:
        gazetteer_paths = {
            'person': 'data/gazetteers/person_names.txt',
            'location': 'data/gazetteers/locations.txt',
            'organization': 'data/gazetteers/organizations.txt'
        }
    
    feature_extractor = FeatureExtractor(use_gazetteers=use_gazetteers, 
                                        gazetteer_paths=gazetteer_paths)
    model = NERModel(c1=0.1, c2=0.1, max_iterations=100)
    evaluator = NEREvaluator()
    
    # Load training data
    print(f"\n2. Loading training data from: {train_path}")
    X_train_sentences, y_train = loader.load_data(train_path)
    
    # Get statistics
    stats = loader.get_statistics(X_train_sentences, y_train)
    print(f"\nTraining Data Statistics:")
    print(f"  Total sentences: {stats['total_sentences']}")
    print(f"  Total tokens: {stats['total_tokens']}")
    print(f"  Avg tokens per sentence: {stats['avg_tokens_per_sentence']:.2f}")
    print(f"  Unique labels: {stats['unique_labels']}")
    print(f"  Entity counts: {stats['entity_counts']}")
    
    # Extract features
    print("\n3. Extracting features from training data...")
    X_train = []
    for sentence in X_train_sentences:
        features = feature_extractor.extract_features_for_sentence(sentence)
        X_train.append(features)
    
    print(f"   Extracted features for {len(X_train)} sentences")
    print(f"   Example features (first token): {list(X_train[0][0].keys())[:10]}...")
    
    # Train model
    print("\n4. Training CRF model...")
    model.train(X_train, y_train)
    
    # Evaluate on training data
    print("\n5. Evaluating on training data...")
    y_train_pred = model.predict(X_train)
    evaluator.print_evaluation(y_train, y_train_pred)
    
    # Evaluate on test data if provided
    if test_path and os.path.exists(test_path):
        print("\n6. Evaluating on test data...")
        X_test_sentences, y_test = loader.load_data(test_path)
        
        # Extract features
        X_test = []
        for sentence in X_test_sentences:
            features = feature_extractor.extract_features_for_sentence(sentence)
            X_test.append(features)
        
        y_test_pred = model.predict(X_test)
        evaluator.print_evaluation(y_test, y_test_pred)
        
        # Entity-level evaluation
        print("\nEntity-Level Evaluation (Exact Match):")
        entity_results = evaluator.evaluate_entity_level(y_test, y_test_pred)
        print(f"  Precision: {entity_results['precision']:.4f}")
        print(f"  Recall:    {entity_results['recall']:.4f}")
        print(f"  F1-Score:  {entity_results['f1_score']:.4f}")
        print(f"  Correct entities: {entity_results['correct_entities']}")
        print(f"  Total predicted: {entity_results['total_predicted']}")
        print(f"  Total true: {entity_results['total_true']}")
    
    # Save model
    print(f"\n7. Saving model to: {model_save_path}")
    model.save_model(model_save_path)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train NER model')
    parser.add_argument('--train', type=str, required=True,
                       help='Path to training data file')
    parser.add_argument('--test', type=str, default=None,
                       help='Path to test data file (optional)')
    parser.add_argument('--model', type=str, default='models/trained_model.pkl',
                       help='Path to save trained model')
    parser.add_argument('--gazetteers', action='store_true',
                       help='Use gazetteer features')
    
    args = parser.parse_args()
    
    train_ner_model(
        train_path=args.train,
        test_path=args.test,
        model_save_path=args.model,
        use_gazetteers=args.gazetteers
    )


if __name__ == "__main__":
    # If no arguments provided, use default paths
    if len(sys.argv) == 1:
        print("No arguments provided. Using diverse dataset...")
        
        # Check if diverse dataset exists
        train_file = 'data/annotated/train.txt'
        test_file = 'data/annotated/test.txt'
        
        if not os.path.exists(train_file):
            print("❌ Training data not found!")
            print("Please run: python create_diverse_dataset.py")
            sys.exit(1)
        
        # Train with defaults
        train_ner_model(
            train_path=train_file,
            test_path=test_file if os.path.exists(test_file) else None,
            model_save_path='models/trained_model.pkl',
            use_gazetteers=False
        )
    else:
        main()