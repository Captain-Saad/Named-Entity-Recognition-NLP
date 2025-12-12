"""
Post-processing filter to remove false positive entities
"""

class EntityFilter:
    def __init__(self):
        # Technical terms that are NOT entities
        self.technical_terms = {
            'bert', 'gpt', 'lstm', 'crf', 'rnn', 'cnn', 'transformer',
            'neural network', 'machine learning', 'deep learning',
            'artificial intelligence', 'natural language processing',
            'computer vision', 'reinforcement learning',
            'conditional random fields', 'support vector machine',
            'random forest', 'decision tree', 'naive bayes',
            'gradient boosting', 'xgboost', 'lightgbm',
            'pytorch', 'tensorflow', 'keras', 'scikit-learn',
            'nlp', 'ml', 'dl', 'ai', 'cv', 'rl',
        }
        
        # Academic terms
        self.academic_terms = {
            'bachelor of science', 'bachelor of arts', 'master of science',
            'master of arts', 'doctor of philosophy', 'phd', 'msc', 'bsc',
            'bachelor', 'master', 'doctorate', 'undergraduate', 'graduate',
            'degree', 'diploma', 'certificate', 'major', 'minor',
            'semester', 'course', 'curriculum', 'syllabus',
        }
        
        # Generic tech terms
        self.generic_tech = {
            'api', 'apis', 'sdk', 'ide', 'gui', 'cli', 'ui', 'ux',
            'database', 'server', 'client', 'frontend', 'backend',
            'algorithm', 'data structure', 'programming', 'coding',
            'software', 'hardware', 'network', 'cloud', 'web',
        }
        
        # Combine all
        self.blacklist = (
            self.technical_terms | 
            self.academic_terms | 
            self.generic_tech
        )
    
    def should_filter(self, entity_text, entity_type):
        """
        Decide if entity should be filtered out
        
        Args:
            entity_text: The entity string
            entity_type: PER, ORG, LOC, or MISC
        
        Returns:
            True if should be removed, False if should keep
        """
        entity_lower = entity_text.lower().strip()
        
        # Filter technical/academic terms
        if entity_lower in self.blacklist:
            return True
        
        # Filter partial matches for long phrases
        for term in self.blacklist:
            if term in entity_lower and len(term) > 3:
                return True
        
        # Filter single-letter entities (except 'I' for locations like "I Street")
        if len(entity_text) <= 2 and entity_type != 'LOC':
            return True
        
        # Filter all-caps acronyms that are generic (AI, ML, API)
        if entity_text.isupper() and len(entity_text) <= 4:
            if entity_lower in {'ai', 'ml', 'dl', 'nlp', 'cv', 'api', 'sdk', 'ide', 'gui'}:
                return True
        
        # Filter "Bachelor/Master of..." patterns
        if entity_lower.startswith(('bachelor of', 'master of', 'doctor of')):
            return True
        
        # Filter person names that appear as ORG
        # (First name only tagged as ORG is likely wrong)
        if entity_type == 'ORG':
            words = entity_text.split()
            if len(words) == 1 and words[0][0].isupper():
                # Single capitalized word as ORG - likely a first name
                # Could be person, check common first names
                common_first_names = {
                    'abubakar', 'muhammad', 'ahmed', 'ali', 'hassan',
                    'john', 'james', 'robert', 'michael', 'william',
                }
                if entity_lower in common_first_names:
                    return True
        
        return False
    
    def filter_entities(self, entities):
        """
        Filter entity dictionary
        
        Args:
            entities: Dict of entity_type -> [entity_strings]
        
        Returns:
            Filtered entity dictionary
        """
        filtered = {}
        
        for entity_type, entity_list in entities.items():
            # Filter each entity
            kept_entities = [
                entity for entity in entity_list
                if not self.should_filter(entity, entity_type)
            ]
            
            # Only add if we have entities left
            if kept_entities:
                filtered[entity_type] = kept_entities
        
        return filtered
    
    def filter_labels(self, tokens, labels):
        """
        Filter labels at token level
        
        Args:
            tokens: List of tokens
            labels: List of IOB labels
        
        Returns:
            Filtered labels (same length as input)
        """
        filtered_labels = []
        current_entity = []
        current_type = None
        start_idx = 0
        
        for i, (token, label) in enumerate(zip(tokens, labels)):
            if label.startswith('B-'):
                # Check previous entity
                if current_entity:
                    entity_text = ' '.join(current_entity)
                    if self.should_filter(entity_text, current_type):
                        # Replace with O tags
                        for j in range(start_idx, i):
                            filtered_labels[j] = 'O'
                
                # Start new entity
                current_type = label.split('-')[1]
                current_entity = [token]
                start_idx = i
                filtered_labels.append(label)
                
            elif label.startswith('I-'):
                current_entity.append(token)
                filtered_labels.append(label)
                
            else:  # O
                # Check previous entity
                if current_entity:
                    entity_text = ' '.join(current_entity)
                    if self.should_filter(entity_text, current_type):
                        # Replace with O tags
                        for j in range(start_idx, i):
                            filtered_labels[j] = 'O'
                
                current_entity = []
                current_type = None
                filtered_labels.append('O')
        
        # Check last entity
        if current_entity:
            entity_text = ' '.join(current_entity)
            if self.should_filter(entity_text, current_type):
                for j in range(start_idx, len(tokens)):
                    filtered_labels[j] = 'O'
        
        return filtered_labels


# Singleton instance
entity_filter = EntityFilter()