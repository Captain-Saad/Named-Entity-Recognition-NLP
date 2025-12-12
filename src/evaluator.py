"""
Evaluation metrics for NER model
"""
from sklearn_crfsuite import metrics
from sklearn.metrics import classification_report, confusion_matrix
from typing import List, Dict, Any
import numpy as np


class NEREvaluator:
    """
    Evaluate NER model performance
    """
    
    def __init__(self):
        pass
    
    def evaluate(self, 
                 y_true: List[List[str]], 
                 y_pred: List[List[str]], 
                 labels: List[str] = None) -> Dict[str, Any]:
        """
        Comprehensive evaluation of NER predictions
        
        Args:
            y_true: True labels (list of label sequences)
            y_pred: Predicted labels (list of label sequences)
            labels: List of labels to evaluate (if None, uses all except 'O')
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if labels is None:
            # Get all unique labels except 'O'
            all_labels = set()
            for seq in y_true:
                all_labels.update(seq)
            labels = sorted([l for l in all_labels if l != 'O'])
        
        # Overall metrics
        precision = metrics.flat_precision_score(y_true, y_pred, 
                                                  average='weighted', 
                                                  labels=labels,
                                                  zero_division=0)
        recall = metrics.flat_recall_score(y_true, y_pred, 
                                           average='weighted', 
                                           labels=labels,
                                           zero_division=0)
        f1 = metrics.flat_f1_score(y_true, y_pred, 
                                   average='weighted', 
                                   labels=labels,
                                   zero_division=0)
        
        # Per-class metrics - using sklearn directly instead of flat_classification_report
        # Flatten the sequences
        y_true_flat = [label for seq in y_true for label in seq]
        y_pred_flat = [label for seq in y_pred for label in seq]
        
        # Generate classification report
        from sklearn.metrics import classification_report
        report = classification_report(
            y_true_flat, 
            y_pred_flat,
            labels=labels,
            digits=4,
            zero_division=0
        )
        
        results = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'classification_report': report,
            'labels_evaluated': labels
        }
        
        return results
    
    def print_evaluation(self, 
                        y_true: List[List[str]], 
                        y_pred: List[List[str]], 
                        labels: List[str] = None):
        """
        Print evaluation metrics in a readable format
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: List of labels to evaluate
        """
        results = self.evaluate(y_true, y_pred, labels)
        
        print("="*70)
        print("NER MODEL EVALUATION RESULTS")
        print("="*70)
        print(f"\nOverall Metrics:")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall:    {results['recall']:.4f}")
        print(f"  F1-Score:  {results['f1_score']:.4f}")
        print(f"\nDetailed Classification Report:")
        print(results['classification_report'])
        print("="*70)
    
    def evaluate_entity_level(self, 
                             y_true: List[List[str]], 
                             y_pred: List[List[str]]) -> Dict[str, Any]:
        """
        Entity-level evaluation (exact match of full entities)
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Entity-level metrics
        """
        true_entities = self._extract_entities(y_true)
        pred_entities = self._extract_entities(y_pred)
        
        # Count matches
        correct = 0
        total_pred = 0
        total_true = 0
        
        entity_types = set()
        entity_types.update(true_entities.keys())
        entity_types.update(pred_entities.keys())
        
        type_stats = {}
        
        for entity_type in entity_types:
            true_set = set(true_entities.get(entity_type, []))
            pred_set = set(pred_entities.get(entity_type, []))
            
            correct_type = len(true_set.intersection(pred_set))
            total_true_type = len(true_set)
            total_pred_type = len(pred_set)
            
            precision_type = correct_type / total_pred_type if total_pred_type > 0 else 0
            recall_type = correct_type / total_true_type if total_true_type > 0 else 0
            f1_type = 2 * precision_type * recall_type / (precision_type + recall_type) if (precision_type + recall_type) > 0 else 0
            
            type_stats[entity_type] = {
                'precision': precision_type,
                'recall': recall_type,
                'f1_score': f1_type,
                'support': total_true_type
            }
            
            correct += correct_type
            total_true += total_true_type
            total_pred += total_pred_type
        
        # Overall entity-level metrics
        precision = correct / total_pred if total_pred > 0 else 0
        recall = correct / total_true if total_true > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'correct_entities': correct,
            'total_predicted': total_pred,
            'total_true': total_true,
            'per_type_stats': type_stats
        }
    
    def _extract_entities(self, label_sequences: List[List[str]]) -> Dict[str, List[tuple]]:
        """
        Extract entities from label sequences
        
        Returns:
            Dictionary mapping entity types to lists of (sentence_idx, start, end) tuples
        """
        entities = {}
        
        for sent_idx, labels in enumerate(label_sequences):
            current_entity = []
            current_type = None
            start_pos = None
            
            for pos, label in enumerate(labels):
                if label.startswith('B-'):
                    # Save previous entity if exists
                    if current_entity:
                        entity_key = (sent_idx, start_pos, pos - 1, current_type)
                        if current_type not in entities:
                            entities[current_type] = []
                        entities[current_type].append(entity_key)
                    
                    # Start new entity
                    current_type = label[2:]
                    start_pos = pos
                    current_entity = [label]
                
                elif label.startswith('I-'):
                    if current_entity and label[2:] == current_type:
                        current_entity.append(label)
                    else:
                        # Inconsistent tag, treat as new entity
                        if current_entity:
                            entity_key = (sent_idx, start_pos, pos - 1, current_type)
                            if current_type not in entities:
                                entities[current_type] = []
                            entities[current_type].append(entity_key)
                        
                        current_type = label[2:]
                        start_pos = pos
                        current_entity = [label]
                
                else:  # 'O' tag
                    if current_entity:
                        entity_key = (sent_idx, start_pos, pos - 1, current_type)
                        if current_type not in entities:
                            entities[current_type] = []
                        entities[current_type].append(entity_key)
                        current_entity = []
                        current_type = None
            
            # Add last entity if exists
            if current_entity:
                entity_key = (sent_idx, start_pos, len(labels) - 1, current_type)
                if current_type not in entities:
                    entities[current_type] = []
                entities[current_type].append(entity_key)
        
        return entities
    
    def confusion_matrix_analysis(self, 
                                  y_true: List[List[str]], 
                                  y_pred: List[List[str]],
                                  labels: List[str] = None) -> np.ndarray:
        """
        Generate confusion matrix for entity tags
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: List of labels
            
        Returns:
            Confusion matrix as numpy array
        """
        # Flatten sequences
        y_true_flat = [label for seq in y_true for label in seq]
        y_pred_flat = [label for seq in y_pred for label in seq]
        
        if labels is None:
            labels = sorted(set(y_true_flat + y_pred_flat))
        
        cm = confusion_matrix(y_true_flat, y_pred_flat, labels=labels)
        
        return cm, labels


if __name__ == "__main__":
    # Test the evaluator
    evaluator = NEREvaluator()
    
    # Sample data
    y_true = [
        ['B-PER', 'I-PER', 'O', 'B-ORG', 'I-ORG'],
        ['O', 'B-LOC', 'O', 'O']
    ]
    
    y_pred = [
        ['B-PER', 'I-PER', 'O', 'B-ORG', 'O'],  # Missed I-ORG
        ['O', 'B-LOC', 'O', 'B-LOC']  # False positive
    ]
    
    print("Sample Evaluation:")
    evaluator.print_evaluation(y_true, y_pred)