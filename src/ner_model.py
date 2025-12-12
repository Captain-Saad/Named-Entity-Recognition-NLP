"""
NER Model using Conditional Random Fields (CRF)
"""
import sklearn_crfsuite
from sklearn_crfsuite import metrics
import joblib
import os
from typing import List, Dict, Any, Tuple


class NERModel:
    """
    Named Entity Recognition model using CRF
    """
    
    def __init__(self, 
                 c1: float = 0.1,
                 c2: float = 0.1,
                 max_iterations: int = 100,
                 all_possible_transitions: bool = True):
        """
        Initialize CRF model
        
        Args:
            c1: L1 regularization coefficient
            c2: L2 regularization coefficient
            max_iterations: Maximum number of iterations for training
            all_possible_transitions: Whether to include all possible label transitions
        """
        self.model = sklearn_crfsuite.CRF(
            algorithm='lbfgs',
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=all_possible_transitions,
            verbose=False
        )
        self.labels = None
    
    def train(self, X_train: List[List[Dict[str, Any]]], y_train: List[List[str]]):
        """
        Train the CRF model
        
        Args:
            X_train: Training features (list of sentences, each sentence is list of feature dicts)
            y_train: Training labels (list of label sequences)
        """
        print("Training CRF model...")
        self.model.fit(X_train, y_train)
        
        # Store unique labels
        self.labels = list(self.model.classes_)
        print(f"Training completed. Model learned {len(self.labels)} labels: {self.labels}")
    
    def predict(self, X: List[List[Dict[str, Any]]]) -> List[List[str]]:
        """
        Predict NER tags for given features
        
        Args:
            X: Features (list of sentences, each sentence is list of feature dicts)
            
        Returns:
            Predicted label sequences
        """
        return self.model.predict(X)
    
    def predict_single(self, features: List[Dict[str, Any]]) -> List[str]:
        """
        Predict NER tags for a single sentence
        
        Args:
            features: List of feature dictionaries for one sentence
            
        Returns:
            Predicted label sequence
        """
        return self.model.predict([features])[0]
    
    def predict_marginals(self, X: List[List[Dict[str, Any]]]) -> List[List[Dict[str, float]]]:
        """
        Predict marginal probabilities for each label
        
        Args:
            X: Features
            
        Returns:
            Marginal probabilities for each token
        """
        return self.model.predict_marginals(X)
    
    def save_model(self, filepath: str):
        """
        Save the trained model to disk
        
        Args:
            filepath: Path to save the model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'labels': self.labels
        }, filepath)
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a trained model from disk
        
        Args:
            filepath: Path to the saved model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        data = joblib.load(filepath)
        self.model = data['model']
        self.labels = data['labels']
        print(f"Model loaded from: {filepath}")
        print(f"Model knows {len(self.labels)} labels: {self.labels}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the trained model
        
        Returns:
            Dictionary with model information
        """
        if self.labels is None:
            return {"status": "Model not trained"}
        
        return {
            "status": "Trained",
            "num_labels": len(self.labels),
            "labels": self.labels,
            "iterations": self.model.num_params_ if hasattr(self.model, 'num_params_') else "N/A"
        }


class NERPredictor:
    """
    High-level predictor that combines preprocessing, feature extraction, and prediction
    """
    
    def __init__(self, model: NERModel, preprocessor, feature_extractor):
        """
        Initialize predictor
        
        Args:
            model: Trained NER model
            preprocessor: Text preprocessor
            feature_extractor: Feature extractor
        """
        self.model = model
        self.preprocessor = preprocessor
        self.feature_extractor = feature_extractor
    
    def predict_text(self, text: str) -> List[Tuple[str, str]]:
        """
        Predict entities in raw text
        
        Args:
            text: Input text string
            
        Returns:
            List of (word, entity_tag) tuples
        """
        # Preprocess text
        sentences = self.preprocessor.preprocess_document(text)
        
        results = []
        for sentence in sentences:
            # Extract features
            features = self.feature_extractor.extract_features_for_sentence(sentence)
            
            # Predict
            predictions = self.model.predict_single(features)
            
            # Combine tokens with predictions
            for (token, pos), label in zip(sentence, predictions):
                results.append((token, label))
        
        return results
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract and group entities by type
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary mapping entity types to lists of entities
        """
        predictions = self.predict_text(text)
        
        entities = {}
        current_entity = []
        current_type = None
        
        for token, label in predictions:
            if label.startswith('B-'):
                # Beginning of new entity
                if current_entity:
                    # Save previous entity
                    entity_text = ' '.join(current_entity)
                    if current_type not in entities:
                        entities[current_type] = []
                    entities[current_type].append(entity_text)
                
                # Start new entity
                current_type = label[2:]  # Remove 'B-' prefix
                current_entity = [token]
            
            elif label.startswith('I-'):
                # Inside entity
                if current_entity and label[2:] == current_type:
                    current_entity.append(token)
                else:
                    # Inconsistent tagging, start new entity
                    if current_entity and current_type:
                        entity_text = ' '.join(current_entity)
                        if current_type not in entities:
                            entities[current_type] = []
                        entities[current_type].append(entity_text)
                    
                    current_type = label[2:]
                    current_entity = [token]
            
            else:
                # Outside any entity (O tag)
                if current_entity:
                    entity_text = ' '.join(current_entity)
                    if current_type not in entities:
                        entities[current_type] = []
                    entities[current_type].append(entity_text)
                    current_entity = []
                    current_type = None
        
        # Add last entity if exists
        if current_entity and current_type:
            entity_text = ' '.join(current_entity)
            if current_type not in entities:
                entities[current_type] = []
            entities[current_type].append(entity_text)
        
        return entities


if __name__ == "__main__":
    print("NER Model module loaded successfully!")
    print("\nThis module provides:")
    print("  - NERModel: CRF-based NER model for training and prediction")
    print("  - NERPredictor: High-level interface for entity extraction from text")