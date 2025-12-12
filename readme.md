# Named Entity Recognition (NER) Project

A Named Entity Recognition system using traditional Machine Learning (CRF) approach for identifying and extracting entities like Person names, Organizations, and Locations from text.

## 🎯 Project Overview

This project implements a NER system using **Conditional Random Fields (CRF)** - a classical machine learning approach that relies on handcrafted features rather than deep learning. This makes it lightweight, interpretable, and suitable for educational purposes.

## 📁 Project Structure

```
ner_project/
│
├── data/
│   ├── raw/                    # Raw text data
│   ├── annotated/              # IOB-tagged training/test data
│   │   ├── train.txt
│   │   └── test.txt
│   └── gazetteers/             # Entity lists for features
│       ├── person_names.txt
│       ├── locations.txt
│       └── organizations.txt
│
├── models/
│   └── trained_model.pkl       # Saved trained model
│
├── src/
│   ├── preprocessor.py         # Text preprocessing and tokenization
│   ├── feature_extractor.py   # Extract handcrafted features
│   ├── data_loader.py          # Load IOB-formatted data
│   ├── ner_model.py            # CRF model implementation
│   └── evaluator.py            # Model evaluation metrics
│
├── utils/
│   └── helpers.py              # Utility functions
│
├── main.py                     # Main application
├── train.py                    # Training script
└── requirements.txt            # Dependencies
```

## 🚀 Getting Started

### Installation

1. **Clone or download the project**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download NLTK data (automatic on first run):**
```python
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
```

## 📚 Usage

### 1. Training the Model

Train with sample data (generated automatically):
```bash
python train.py
```

Train with custom data:
```bash
python train.py --train data/annotated/train.txt --test data/annotated/test.txt --model models/my_model.pkl
```

With gazetteer features:
```bash
python train.py --train data/annotated/train.txt --gazetteers
```

### 2. Using the Trained Model

**Interactive Mode:**
```bash
python main.py --interactive
```

**Process Text:**
```bash
python main.py --text "Apple Inc. is headquartered in Cupertino, California."
```

**Process File:**
```bash
python main.py --file data/raw/sample_data.txt --details
```

**Demo (no arguments):**
```bash
python main.py
```

## 📊 Data Format

Training data should be in IOB (Inside-Outside-Beginning) format:

```
Apple NNP B-ORG
Inc. NNP I-ORG
is VBZ O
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
. . O
```

**Format:**
- Each line: `WORD POS_TAG IOB_TAG`
- Blank line separates sentences
- Tags: `B-TYPE` (beginning), `I-TYPE` (inside), `O` (outside)
- Types: `PER` (person), `ORG` (organization), `LOC` (location)

## 🔧 Features Extracted

The system extracts handcrafted features including:

1. **Word Features:**
   - Word itself (lowercased)
   - Capitalization patterns (isupper, istitle)
   - Word type (isdigit, isalpha)

2. **Shape Features:**
   - Word shape (e.g., "Apple" → "Xxxxx")
   - Short shape (e.g., "Apple" → "Xx")

3. **Affix Features:**
   - Prefixes (first 2-3 characters)
   - Suffixes (last 2-3 characters)

4. **Context Features:**
   - Previous word features
   - Next word features

5. **Linguistic Features:**
   - Part-of-Speech (POS) tags
   - Position in sentence

6. **Gazetteer Features (optional):**
   - Membership in entity lists

## 📈 Model Evaluation

The system provides comprehensive evaluation metrics:

- **Token-level metrics:** Precision, Recall, F1-score
- **Entity-level metrics:** Exact match evaluation
- **Per-class performance:** Metrics for each entity type
- **Confusion matrix:** Detailed error analysis

## 🎓 Educational Value

This project demonstrates:

1. **Traditional NLP pipeline:**
   - Tokenization → Feature Extraction → Classification

2. **Feature Engineering:**
   - Handcrafted features vs learned features
   - Importance of linguistic knowledge

3. **Sequence Labeling:**
   - CRF for structured prediction
   - IOB tagging scheme

4. **Model Evaluation:**
   - Multiple evaluation perspectives
   - Understanding model errors

## 🔍 Example Output

**Input:**
```
Apple Inc. is headquartered in Cupertino, California. Steve Jobs founded the company.
```

**Output:**
```
Extracted Entities:
==================================================

ORG:
  - Apple Inc.

LOC:
  - Cupertino
  - California

PER:
  - Steve Jobs
```

## 🛠️ Customization

### Adding New Entity Types

1. Update IOB tags in training data (e.g., `B-DATE`, `I-DATE`)
2. Optionally add gazetteer list
3. Retrain the model

### Improving Performance

1. **Add more training data**
2. **Tune hyperparameters:** `c1`, `c2`, `max_iterations` in `train.py`
3. **Add gazetteer lists** for known entities
4. **Engineer new features** in `feature_extractor.py`
5. **Adjust context window** (add more previous/next words)

## 📝 Notes

- Model is lightweight (~1-5 MB depending on training data)
- Training is fast (seconds to minutes on CPU)
- No GPU required
- Easily interpretable features
- Good for educational purposes and baseline systems

## 🤝 Contributing

This is an educational project. Feel free to:
- Add new features
- Improve documentation
- Create better sample datasets
- Add visualization tools

## 📄 License

Educational use - Free to modify and distribute

## 👨‍💻 Author

Created for Natural Language Processing course

---

**Happy Learning! 🎉**# Named-Entity-Recognition-NLP
