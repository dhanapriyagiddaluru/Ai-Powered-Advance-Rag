import re
from typing import List, Dict
from core.interfaces import BaseChunker

class WordBoundaryChunker(BaseChunker):
    def __init__(self, chunk_size: int = 700, overlap: int = 150):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def create_chunks(self, documents: List[Dict]) -> List[Dict]:
        chunks = []

        for document in documents:
            filename = document["filename"]
            text = document["text"]

            # Using regex to find word boundaries for cleaner chunks
            words = re.findall(r'\S+|\n', text)
            
            start_idx = 0
            chunk_id = 1
            
            while start_idx < len(words):
                # Calculate end_idx based on character count approx
                current_length = 0
                end_idx = start_idx
                
                while end_idx < len(words) and current_length + len(words[end_idx]) < self.chunk_size:
                    current_length += len(words[end_idx]) + 1 # +1 for space
                    end_idx += 1
                
                # If a single word is larger than chunk size
                if end_idx == start_idx:
                    end_idx += 1
                    
                chunk_text = " ".join(words[start_idx:end_idx]).strip()
                
                chunks.append({
                    "filename": filename,
                    "chunk_id": chunk_id,
                    "text": chunk_text
                })
                
                # Calculate overlap backward in words
                overlap_length = 0
                overlap_idx = end_idx - 1
                while overlap_idx > start_idx and overlap_length + len(words[overlap_idx]) < self.overlap:
                    overlap_length += len(words[overlap_idx]) + 1
                    overlap_idx -= 1
                    
                start_idx = overlap_idx + 1 if overlap_idx + 1 < end_idx else end_idx
                chunk_id += 1

        return chunks
