import pandas as pd
import numpy as np
from typing import List, Dict, Any

def preprocess_data(file_path: str) -> List[Dict[str, Any]]:
    """
    Preprocess financial data from CSV files.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        List of dictionaries containing processed data
    """
    try:
        # Read CSV file
        df = pd.read_csv(file_path)
        
        # Basic preprocessing
        # Remove rows with missing values
        df = df.dropna()
        
        # Convert to list of dictionaries
        processed_data = []
        
        for _, row in df.iterrows():
            # Create a text representation of the row
            text = " ".join([f"{col}: {val}" for col, val in row.items()])
            
            processed_data.append({
                'id': str(row.get('id', _)),
                'text': text,
                'metadata': row.to_dict()
            })
        
        return processed_data
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return []

def load_all_data() -> List[Dict[str, Any]]:
    """
    Load and preprocess all financial data files.
    
    Returns:
        Combined list of all processed data
    """
    data_files = [
        'financial_reports.csv',
        'market_data.csv',
        'news_articles.csv'
    ]
    
    all_data = []
    
    for file_path in data_files:
        try:
            processed = preprocess_data(file_path)
            all_data.extend(processed)
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
    
    return all_data

def clean_text(text: str) -> str:
    """
    Clean and normalize text data.
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text string
    """
    if pd.isna(text):
        return ""
    
    # Convert to string
    text = str(text)
    
    # Remove extra whitespace
    text = " ".join(text.split())
    
    # Convert to lowercase
    text = text.lower()
    
    return text

def extract_key_metrics(text: str) -> Dict[str, float]:
    """
    Extract key financial metrics from text.
    
    Args:
        text: Text containing financial data
        
    Returns:
        Dictionary of extracted metrics
    """
    import re
    
    metrics = {}
    
    # Extract numbers with context
    patterns = {
        'revenue': r'revenue[:\s]*([0-9,]+(?:\.[0-9]+)?)',
        'profit': r'profit[:\s]*([0-9,]+(?:\.[0-9]+)?)',
        'eps': r'eps[:\s]*([0-9,]+(?:\.[0-9]+)?)',
        'pe_ratio': r'p/e[:\s]*([0-9,]+(?:\.[0-9]+)?)',
        'market_cap': r'market cap[:\s]*([0-9,]+(?:\.[0-9]+)?)'
    }
    
    for metric, pattern in patterns.items():
        matches = re.findall(pattern, text.lower())
        if matches:
            try:
                metrics[metric] = float(matches[0].replace(',', ''))
            except:
                metrics[metric] = 0.0
    
    return metrics
