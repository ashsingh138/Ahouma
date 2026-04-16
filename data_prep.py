import pandas as pd

def preprocess_facets(csv_path):
    df = pd.read_csv(csv_path)
    print(df.columns)
    # 1. Clean & Preprocess
    df.drop_duplicates(subset=['Facet_Name'], inplace=True)
    df.fillna('No description provided', inplace=True)
    
   
    
    df['Category'] = df['Facet_Name'].apply(categorize_facet) 
    df['Evaluation_Criteria'] = df['Description'].apply(generate_criteria)
    df['Few_Shot_Example'] = "Input: '...'\nOutput: 1" 
    
    return df

def generate_criteria(description):
    return f"-2: Major violation/absence. -1: Minor violation. 0: Neutral. 1: Good presence. 2: Excellent/Perfect presence of: {description}"