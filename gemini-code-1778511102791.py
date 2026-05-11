import os
import json
import time
import pandas as pd
from pdf2image import convert_from_path
import google.generativeai as genai
from tqdm import tqdm

# --- CONFIGURATION ---
genai.configure(api_key="YOUR_GEMINI_API_KEY")
model = genai.GenerativeModel('gemini-1.5-flash')

SOURCE_FOLDER = "./my_deeds" 
OUTPUT_CSV = "deed_analysis_master.csv"

def get_processed_files():
    if not os.path.exists(OUTPUT_CSV):
        return set()
    try:
        df = pd.read_csv(OUTPUT_CSV)
        return set(df['filename'].unique())
    except:
        return set()

def process_deeds(batch_limit=50):
    processed_set = get_processed_files()
    all_files = [f for f in os.listdir(SOURCE_FOLDER) if f.lower().endswith('.pdf')]
    queue = [f for f in all_files if f not in processed_set]

    print(f"Total files: {len(all_files)} | Remaining: {len(queue)}")
    current_batch = queue[:batch_limit]
    
    for filename in tqdm(current_batch, desc="Processing Batch"):
        file_path = os.path.join(SOURCE_FOLDER, filename)
        
        try:
            # 200 DPI is sufficient for Gemini's vision capabilities
            images = convert_from_path(file_path, dpi=200)
            
            # THE ENHANCED PROMPT
            prompt = """
            Analyze these deed images and provide a JSON response. 
            
            Strict Guidelines:
            1. use_restrictions: Summarize primary land use limits.
            2. setbacks: List front, side, and rear requirements. If the document refers to a map rather than listing numbers, state 'Refer to Recorded Plat'.
            3. min_value_and_lot: Extract the minimum building cost/value and minimum lot size.
            4. term_length: Initial duration of the restrictions (e.g., 25 years).
            5. renewal_logic: Do they auto-renew? If a specific vote percentage (e.g., 51% or 2/3) is required to cancel or change them, include that percentage.
            6. deed_year: Extract the year the document was filed or signed. This is critical for building value context.
            
            Return ONLY raw JSON. Use null if a value is absolutely not found.
            """
            
            # Optimization: Send first 5 and last 5 pages (where 99% of this info lives)
            pages_to_send = images[:5] + images[-5:] if len(images) > 10 else images
            
            response = model.generate_content([prompt] + pages_to_send)
            
            # Clean JSON formatting
            raw_text = response.text.replace('```json', '').replace('
```', '').strip()
            data = json.loads(raw_text)
            
            # Metadata
            data['filename'] = filename
            data['processed_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
            
            # Write immediately to CSV
            df_row = pd.DataFrame([data])
            df_row.to_csv(OUTPUT_CSV, mode='a', header=not os.path.exists(OUTPUT_CSV), index=False)
            
            # Rate limiting governor
            time.sleep(2) 
            
        except Exception as e:
            print(f"\nError processing {filename}: {e}")
            continue

if __name__ == "__main__":
    # You can change 100 to any number to process larger or smaller chunks
    process_deeds(batch_limit=100)