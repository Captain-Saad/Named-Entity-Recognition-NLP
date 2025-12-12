"""
Utility helper functions for NER project
"""
import os
from typing import List, Tuple


def ensure_dir(directory: str):
    """
    Ensure directory exists, create if it doesn't
    
    Args:
        directory: Directory path
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")


def read_file(filepath: str) -> str:
    """
    Read text from file
    
    Args:
        filepath: Path to file
        
    Returns:
        File contents as string
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


def write_file(filepath: str, content: str):
    """
    Write text to file
    
    Args:
        filepath: Path to file
        content: Content to write
    """
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)


def print_colored(text: str, color: str = 'green'):
    """
    Print colored text (simple version for terminal)
    
    Args:
        text: Text to print
        color: Color name (green, red, yellow, blue)
    """
    colors = {
        'green': '\033[92m',
        'red': '\033[91m',
        'yellow': '\033[93m',
        'blue': '\033[94m',
        'reset': '\033[0m'
    }
    
    color_code = colors.get(color, colors['reset'])
    print(f"{color_code}{text}{colors['reset']}")


def format_iob_output(tokens: List[str], tags: List[str]) -> str:
    """
    Format tokens and tags in IOB format for display
    
    Args:
        tokens: List of tokens
        tags: List of IOB tags
        
    Returns:
        Formatted string
    """
    lines = []
    for token, tag in zip(tokens, tags):
        lines.append(f"{token:20s} {tag}")
    return '\n'.join(lines)


def highlight_entities(text: str, entities: dict) -> str:
    """
    Create a highlighted version of text with entity markers
    
    Args:
        text: Original text
        entities: Dictionary of entity types to entity lists
        
    Returns:
        Text with entity markers
    """
    # Simple version: wrap entities in brackets with type
    result = text
    for entity_type, entity_list in entities.items():
        for entity in entity_list:
            marker = f"[{entity}]_{entity_type}"
            result = result.replace(entity, marker)
    
    return result


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test colored print
    print_colored("Success message", "green")
    print_colored("Error message", "red")
    print_colored("Warning message", "yellow")
    
    # Test IOB formatting
    tokens = ['Apple', 'Inc.', 'is', 'in', 'California']
    tags = ['B-ORG', 'I-ORG', 'O', 'O', 'B-LOC']
    print("\nIOB Format:")
    print(format_iob_output(tokens, tags))
    
    # Test entity highlighting
    text = "Apple Inc. is in California"
    entities = {'ORG': ['Apple Inc.'], 'LOC': ['California']}
    print("\nHighlighted Text:")
    print(highlight_entities(text, entities))