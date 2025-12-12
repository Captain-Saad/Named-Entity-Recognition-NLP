"""
Flask Backend for NER System - COMPLETE IMPROVED VERSION
- Auto-formatting for better generalization
- Entity filtering to remove false positives
- Serves the trained CRF model via REST API
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os
import re

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.ner_model import NERModel
from src.feature_extractor import FeatureExtractor
from src.preprocessor import TextPreprocessor

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend requests

# Load model and components
print("Loading NER model...")
model = NERModel()
model.load_model('models/trained_model.pkl')
preprocessor = TextPreprocessor()
feature_extractor = FeatureExtractor()
print("✅ Model loaded successfully!")


# ============================================================================
# ENTITY FILTER - Removes false positives
# ============================================================================

class EntityFilter:
    def __init__(self):
        # Technical AI/ML terms that are NOT entities
        self.technical_terms = {
            'bert', 'gpt', 'gpt-2', 'gpt-3', 'gpt-4', 'lstm', 'crf', 'rnn', 'cnn', 
            'transformer', 'attention', 'encoder', 'decoder',
            'neural network', 'machine learning', 'deep learning',
            'artificial intelligence', 'natural language processing',
            'computer vision', 'reinforcement learning',
            'conditional random fields', 'support vector machine', 'svm',
            'random forest', 'decision tree', 'naive bayes',
            'gradient boosting', 'xgboost', 'lightgbm', 'catboost',
        }
        
        # Frameworks and libraries
        self.frameworks = {
            'pytorch', 'tensorflow', 'keras', 'scikit-learn', 'sklearn',
            'pandas', 'numpy', 'scipy', 'matplotlib', 'seaborn',
            'huggingface', 'transformers', 'spacy', 'nltk',
            'opencv', 'pillow', 'flask', 'django', 'fastapi',
            'react', 'vue', 'angular', 'node', 'express',
        }
        
        # Academic terms
        self.academic_terms = {
            'bachelor of science', 'bachelor of arts', 'bachelor of',
            'master of science', 'master of arts', 'master of',
            'doctor of philosophy', 'phd', 'msc', 'bsc', 'ba', 'ma',
            'bachelor', 'master', 'doctorate', 'doctoral',
            'undergraduate', 'graduate', 'postgraduate',
            'degree', 'diploma', 'certificate', 
            'major', 'minor', 'concentration',
            'semester', 'course', 'curriculum', 'syllabus',
        }
        
        # Generic tech terms
        self.generic_tech = {
            'api', 'apis', 'rest api', 'rest', 'restful',
            'sdk', 'ide', 'gui', 'cli', 'ui', 'ux',
            'database', 'sql', 'nosql', 'mongodb', 'mysql', 'postgresql',
            'server', 'client', 'frontend', 'backend', 'fullstack',
            'algorithm', 'data structure', 'programming', 'coding',
            'software', 'hardware', 'network', 'cloud', 'web',
            'http', 'https', 'tcp', 'ip', 'dns', 'ssl', 'tls',
            'json', 'xml', 'yaml', 'csv', 'html', 'css', 'javascript',
        }
        
        # Common abbreviations
        self.abbreviations = {
            'ai', 'ml', 'dl', 'nlp', 'cv', 'rl', 'gan', 'vae',
            'cnn', 'rnn', 'lstm', 'gru', 'bert', 'gpt',
            'api', 'sdk', 'ide', 'gui', 'cli', 'ui', 'ux',
        }
        
        # Combine all blacklists
        self.blacklist = (
            self.technical_terms | 
            self.frameworks |
            self.academic_terms | 
            self.generic_tech |
            self.abbreviations
        )
    
    def should_filter(self, entity_text, entity_type):
        """Decide if entity should be filtered out"""
        entity_lower = entity_text.lower().strip()
        
        # Direct blacklist match
        if entity_lower in self.blacklist:
            return True
        
        # Check if blacklisted term is contained in entity
        for term in self.blacklist:
            if len(term) > 3 and term in entity_lower:
                if f" {term} " in f" {entity_lower} " or \
                   entity_lower.startswith(f"{term} ") or \
                   entity_lower.endswith(f" {term}"):
                    return True
        
        # Filter very short entities
        if len(entity_text) <= 2 and entity_type in ['ORG', 'MISC']:
            return True
        
        # Filter common tech acronyms
        if entity_text.isupper() and len(entity_text) <= 4:
            if entity_lower in self.abbreviations:
                return True
        
        # Filter degree patterns
        degree_patterns = ['bachelor of', 'master of', 'doctor of']
        for pattern in degree_patterns:
            if entity_lower.startswith(pattern):
                return True
        
        # Filter "in [field]" patterns
        if entity_lower.startswith('in ') and entity_type == 'ORG':
            return True
        
        # Filter single first names tagged as ORG
        if entity_type == 'ORG':
            words = entity_text.split()
            if len(words) == 1 and words[0][0].isupper():
                common_first_names = {
                    'abubakar', 'abu', 'bakar', 'muhammad', 'ahmed', 
                    'ali', 'hassan', 'john', 'james', 'robert', 'michael',
                }
                if entity_lower in common_first_names:
                    return True
        
        return False
    
    def filter_entities(self, entities):
        """Filter entity dictionary"""
        filtered = {}
        
        for entity_type, entity_list in entities.items():
            kept_entities = []
            for entity in entity_list:
                if not self.should_filter(entity, entity_type):
                    kept_entities.append(entity)
                else:
                    print(f"  [FILTERED] {entity_type}: {entity}")
            
            if kept_entities:
                filtered[entity_type] = kept_entities
        
        return filtered
    
    def filter_labels(self, tokens, labels):
        """Filter labels at token level"""
        filtered_labels = list(labels)
        
        i = 0
        while i < len(labels):
            if labels[i].startswith('B-'):
                entity_type = labels[i].split('-')[1]
                start_idx = i
                entity_tokens = [tokens[i]]
                i += 1
                
                while i < len(labels) and labels[i].startswith('I-'):
                    entity_tokens.append(tokens[i])
                    i += 1
                
                end_idx = i
                entity_text = ' '.join(entity_tokens)
                
                if self.should_filter(entity_text, entity_type):
                    for j in range(start_idx, end_idx):
                        filtered_labels[j] = 'O'
                    print(f"  [FILTERED] {entity_type}: {entity_text}")
            else:
                i += 1
        
        return filtered_labels


# Initialize entity filter
entity_filter = EntityFilter()


# ============================================================================
# TEXT FORMATTING - Improves generalization
# ============================================================================

def format_for_ner(text):
    """
    Auto-format text for better NER results
    Capitalizes known entities and improves structure
    """
    # Known entities that should be capitalized
    known_entities = {
        # Tech companies
        'apple': 'Apple',
        'microsoft': 'Microsoft',
        'google': 'Google',
        'alphabet': 'Alphabet',
        'amazon': 'Amazon',
        'facebook': 'Facebook',
        'meta': 'Meta',
        'tesla': 'Tesla',
        'twitter': 'Twitter',
        'netflix': 'Netflix',
        'uber': 'Uber',
        'airbnb': 'Airbnb',
        'ibm': 'IBM',
        'oracle': 'Oracle',
        'intel': 'Intel',
        'nvidia': 'NVIDIA',
        'amd': 'AMD',
        
        # Common people
        'biden': 'Biden',
        'trump': 'Trump',
        'obama': 'Obama',
        'clinton': 'Clinton',
        'elon musk': 'Elon Musk',
        'jeff bezos': 'Jeff Bezos',
        'bill gates': 'Bill Gates',
        'mark zuckerberg': 'Mark Zuckerberg',
        'tim cook': 'Tim Cook',
        'satya nadella': 'Satya Nadella',
        'sundar pichai': 'Sundar Pichai',
        
        # Locations
        'new york': 'New York',
        'los angeles': 'Los Angeles',
        'san francisco': 'San Francisco',
        'california': 'California',
        'texas': 'Texas',
        'florida': 'Florida',
        'washington': 'Washington',
        'london': 'London',
        'paris': 'Paris',
        'tokyo': 'Tokyo',
        'beijing': 'Beijing',
        'moscow': 'Moscow',
        'united states': 'United States',
        'united kingdom': 'United Kingdom',
        'pakistan': 'Pakistan',
        'lahore': 'Lahore',
        'karachi': 'Karachi',
        'islamabad': 'Islamabad',
        
        # Universities
        'stanford': 'Stanford',
        'harvard': 'Harvard',
        'mit': 'MIT',
        'yale': 'Yale',
        'oxford': 'Oxford',
        'cambridge': 'Cambridge',
        'information technology university': 'Information Technology University',
    }
    
    # Replace known entities (case-insensitive)
    for old, new in known_entities.items():
        pattern = re.compile(r'\b' + re.escape(old) + r'\b', re.IGNORECASE)
        text = pattern.sub(new, text)
    
    # Capitalize first letter of sentences
    sentences = re.split(r'([.!?]\s+)', text)
    formatted_sentences = []
    for i, part in enumerate(sentences):
        if i % 2 == 0 and part:  # Actual sentence, not delimiter
            formatted_sentences.append(part[0].upper() + part[1:] if len(part) > 0 else part)
        else:
            formatted_sentences.append(part)
    text = ''.join(formatted_sentences)
    
    # Ensure first character is uppercase
    if text:
        text = text[0].upper() + text[1:]
    
    return text


# ============================================================================
# ENTITY CONVERSION
# ============================================================================

def convert_iob_to_entities(tokens, labels):
    """
    Convert IOB labels to entity dictionary
    
    Args:
        tokens: List of tokens
        labels: List of IOB labels
    
    Returns:
        Dictionary of entity types to entity strings
    """
    entities = {
        'PER': [],
        'ORG': [],
        'LOC': [],
        'MISC': []
    }
    
    current_entity = []
    current_type = None
    
    for token, label in zip(tokens, labels):
        if label.startswith('B-'):
            # Save previous entity if exists
            if current_entity and current_type:
                entity_text = ' '.join(current_entity)
                entities[current_type].append(entity_text)
            
            # Start new entity
            current_type = label.split('-')[1]
            current_entity = [token]
            
        elif label.startswith('I-'):
            # Continue entity
            entity_type = label.split('-')[1]
            if current_type == entity_type:
                current_entity.append(token)
            else:
                # Type mismatch, start new entity
                if current_entity and current_type:
                    entity_text = ' '.join(current_entity)
                    entities[current_type].append(entity_text)
                current_type = entity_type
                current_entity = [token]
                
        else:  # O tag
            # Save previous entity if exists
            if current_entity and current_type:
                entity_text = ' '.join(current_entity)
                entities[current_type].append(entity_text)
            current_entity = []
            current_type = None
    
    # Save last entity if exists
    if current_entity and current_type:
        entity_text = ' '.join(current_entity)
        entities[current_type].append(entity_text)
    
    # Remove empty lists
    entities = {k: v for k, v in entities.items() if v}
    
    return entities


# ============================================================================
# API ROUTES
# ============================================================================

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict NER tags for input text
    
    Request JSON:
        {
            "text": "apple ceo tim cook spoke at stanford"
        }
    
    Response JSON:
        {
            "original_text": "apple ceo tim cook spoke at stanford",
            "formatted_text": "Apple CEO Tim Cook spoke at Stanford",
            "tokens": ["Apple", "CEO", "Tim", "Cook", "spoke", "at", "Stanford"],
            "labels": ["B-ORG", "O", "B-PER", "I-PER", "O", "O", "B-ORG"],
            "entities": {
                "ORG": ["Apple", "Stanford"],
                "PER": ["Tim Cook"]
            },
            "total_entities": 3,
            "success": true
        }
    """
    try:
        # Get input text
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'Missing "text" field in request'
            }), 400
        
        original_text = data['text'].strip()
        
        if not original_text:
            return jsonify({
                'error': 'Empty text provided'
            }), 400
        
        print(f"\n{'='*70}")
        print(f"Processing: {original_text[:50]}...")
        
        # AUTO-FORMAT TEXT FOR BETTER RESULTS
        formatted_text = format_for_ner(original_text)
        if original_text != formatted_text:
            print(f"Original:  {original_text}")
            print(f"Formatted: {formatted_text}")
        
        # Preprocess text
        tokens = preprocessor.tokenize(formatted_text)
        pos_tags = preprocessor.get_pos_tags(tokens)
        
        # Extract features
        sentence = list(zip(tokens, [tag for _, tag in pos_tags]))
        features = feature_extractor.extract_features_for_sentence(sentence)
        
        # Predict labels
        labels = model.predict([features])[0]
        print(f"\nRaw predictions: {len([l for l in labels if l != 'O'])} entities")
        
        # FILTER FALSE POSITIVES
        print("\nFiltering false positives...")
        labels = entity_filter.filter_labels(tokens, labels)
        
        # Convert to entities
        entities = convert_iob_to_entities(tokens, labels)
        
        # EXTRA SAFETY FILTER
        entities = entity_filter.filter_entities(entities)
        
        # Count entities found
        total_entities = sum(len(v) for v in entities.values())
        print(f"\nFinal: {total_entities} entities")
        for entity_type, entity_list in entities.items():
            print(f"  {entity_type}: {entity_list}")
        print(f"{'='*70}\n")
        
        # Return response
        return jsonify({
            'original_text': original_text,
            'formatted_text': formatted_text,
            'tokens': tokens,
            'labels': labels,
            'entities': entities,
            'total_entities': total_entities,
            'success': True
        })
        
    except Exception as e:
        print(f"\n❌ Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': f'Prediction failed: {str(e)}',
            'success': False
        }), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'auto_formatting': True,
        'entity_filtering': True,
        'message': 'NER API is running with auto-formatting and entity filtering'
    })


@app.route('/', methods=['GET'])
def home():
    """Home endpoint with API information"""
    return jsonify({
        'service': 'NER API - Complete Improved Version',
        'version': '2.0',
        'model': 'CRF',
        'features': [
            'Auto-formatting for better generalization',
            'Entity filtering to remove false positives',
            'Known entity recognition',
            'Case-insensitive matching'
        ],
        'endpoints': {
            '/predict': 'POST - Predict NER tags',
            '/health': 'GET - Health check',
            '/': 'GET - API information'
        },
        'example_request': {
            'url': '/predict',
            'method': 'POST',
            'body': {
                'text': 'apple ceo tim cook spoke at stanford'
            }
        },
        'improvements': {
            'formatting': 'Automatically capitalizes known entities',
            'filtering': 'Removes technical terms, degrees, and abbreviations'
        }
    })


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 NER API SERVER - COMPLETE IMPROVED VERSION")
    print("="*70)
    print("\n✨ Features:")
    print("   • Auto-formatting for casual text")
    print("   • Entity filtering for false positives")
    print("   • Known entity recognition (50+ entities)")
    print("   • Case-insensitive matching")
    print("\n📡 Server starting on http://localhost:5000")
    print("\n📋 Endpoints:")
    print("   GET  /           - API information")
    print("   GET  /health     - Health check")
    print("   POST /predict    - NER prediction")
    print("\n💡 Examples:")
    print("   ✅ 'apple ceo tim cook' → 'Apple CEO Tim Cook'")
    print("   ✅ Filters: BERT, AI, APIs, Bachelor of Science")
    print("   ✅ Keeps: Real companies, people, locations")
    print("\n💡 Frontend: Open ner_frontend.html or ner_debug.html")
    print("⏹️  Press CTRL+C to stop\n")
    print("="*70 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)