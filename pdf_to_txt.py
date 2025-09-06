import pdfplumber
import os

def pdf_to_txt(pdf_path, txt_path, batch_size=20):
    """
    Convert a PDF to a plain text file in batches.
    
    pdf_path: Path to the PDF file
    txt_path: Path to save the .txt file
    batch_size: Number of pages to process per batch
    """
    text_content = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        print(f"Total pages: {total_pages}")
        
        for start in range(0, total_pages, batch_size):
            end = min(start + batch_size, total_pages)
            print(f"Processing pages {start+1} to {end}...")
            
            for i in range(start, end):
                try:
                    page = pdf.pages[i]
                    text = page.extract_text()
                    if text:
                        cleaned = " ".join(text.split())
                        text_content.append(cleaned)
                except Exception as e:
                    text_content.append(f"\n[Error reading page {i+1}: {e}]\n")
    
    # Save combined text
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(text_content))
    
    print(f"Saved: {txt_path}")

# Example usage:
pdf_to_txt("data/risalah.pdf", "data/risalah.txt")
