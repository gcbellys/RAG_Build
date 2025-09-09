#!/usr/bin/env python3
"""
Symptom Organ Searcher
Input: symptom text
Output: similar symptoms with their associated organs
"""

import faiss
import json
import os
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SymptomOrganSearcher:
    """Symptom Organ Searcher"""
    
    def __init__(self, index_dir: str):
        """
        Initialize searcher
        
        Args:
            index_dir: Enhanced index directory
        """
        self.index_dir = index_dir
        self.model = None
        self.symptoms_index = None
        self.enhanced_symptoms = None
        self.enhanced_units = None
        
        # Load data
        self._load_data()
        self._load_model()
    
    def _load_data(self):
        """Load index and data"""
        try:
            logger.info("Loading enhanced index data...")
            
            # Load symptoms index
            symptoms_index_path = os.path.join(self.index_dir, "symptoms.index")
            if os.path.exists(symptoms_index_path):
                self.symptoms_index = faiss.read_index(symptoms_index_path)
                logger.info(f"Symptoms index loaded: {self.symptoms_index.ntotal} vectors")
            
            # Load enhanced data
            symptoms_path = os.path.join(self.index_dir, "enhanced_symptoms.json")
            with open(symptoms_path, 'r', encoding='utf-8') as f:
                self.enhanced_symptoms = json.load(f)
            logger.info(f"Enhanced symptoms loaded: {len(self.enhanced_symptoms)} symptoms")
            
            units_path = os.path.join(self.index_dir, "enhanced_units.json")
            with open(units_path, 'r', encoding='utf-8') as f:
                self.enhanced_units = json.load(f)
            logger.info(f"Enhanced units loaded: {len(self.enhanced_units)} units")
                
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            raise
    
    def _load_model(self):
        """Load SentenceTransformer model"""
        try:
            logger.info("Loading model...")
            self.model = SentenceTransformer("cambridgeltl/SapBERT-from-PubMedBERT-fulltext", device='cuda')
            logger.info(f"Model loaded successfully, vector dimension: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def search_similar_symptoms(self, query_symptom: str, top_k: int = 5) -> List[Dict]:
        """
        Search for similar symptoms
        
        Args:
            query_symptom: Input symptom text
            top_k: Number of results to return
            
        Returns:
            List of similar symptoms with organ information
        """
        logger.info(f"Searching for symptoms similar to: {query_symptom}")
        
        # Encode query
        query_vector = self.model.encode([query_symptom], convert_to_numpy=True)[0]
        
        # Search in symptoms index
        distances, indices = self.symptoms_index.search(
            query_vector.reshape(1, -1).astype('float32'), 
            top_k
        )
        
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.enhanced_symptoms):
                symptom = self.enhanced_symptoms[idx]
                
                # Calculate similarity score (convert distance to similarity)
                similarity_score = 1.0 / (1.0 + distance)
                
                # Find associated organs for this symptom
                organs = self._find_symptom_organs(symptom['s_id'])
                
                result = {
                    'rank': i + 1,
                    'symptom_id': symptom['s_id'],
                    'symptom_text': symptom['text'],
                    'similarity_score': similarity_score,
                    'distance': float(distance),
                    'associated_organs': organs,
                    'organ_count': len(organs)
                }
                
                results.append(result)
        
        return results
    
    def _find_symptom_organs(self, symptom_id: str) -> List[Dict]:
        """
        Find organs associated with a symptom
        
        Args:
            symptom_id: Symptom ID
            
        Returns:
            List of organs with diagnosis information
        """
        organs = []
        organ_dict = {}
        
        # Find all units associated with this symptom
        for unit in self.enhanced_units:
            if unit['parent_s_id'] == symptom_id:
                organ_name = unit.get('organ', 'Unknown')
                diagnosis = unit.get('diagnosis_text', '')
                
                if organ_name not in organ_dict:
                    organ_dict[organ_name] = {
                        'organ_name': organ_name,
                        'diagnoses': [],
                        'unit_count': 0
                    }
                
                organ_dict[organ_name]['diagnoses'].append(diagnosis)
                organ_dict[organ_name]['unit_count'] += 1
        
        # Convert to list and sort by unit count
        organs = list(organ_dict.values())
        organs.sort(key=lambda x: x['unit_count'], reverse=True)
        
        return organs
    
    def print_search_results(self, results: List[Dict], query: str):
        """Print search results in a clear format"""
        print(f"\n{'='*80}")
        print(f"SYMPTOM SEARCH RESULTS")
        print(f"{'='*80}")
        print(f"Query: {query}")
        print(f"Found {len(results)} similar symptoms")
        print(f"{'='*80}")
        
        for result in results:
            print(f"\nRank {result['rank']}: {result['symptom_id']}")
            print(f"Similarity Score: {result['similarity_score']:.4f}")
            print(f"Distance: {result['distance']:.4f}")
            print(f"Symptom Text: {result['symptom_text']}")
            print(f"Associated Organs: {result['organ_count']}")
            
            if result['associated_organs']:
                for i, organ in enumerate(result['associated_organs']):
                    print(f"  {i+1}. {organ['organ_name']} ({organ['unit_count']} diagnoses)")
                    # Show first few diagnoses
                    for j, diagnosis in enumerate(organ['diagnoses'][:3]):
                        print(f"     - {diagnosis[:80]}...")
                    if len(organ['diagnoses']) > 3:
                        print(f"     ... and {len(organ['diagnoses']) - 3} more")
            else:
                print("  No associated organs found")
            
            print("-" * 60)
    
    def save_results(self, results: List[Dict], query: str, filename: str = "symptom_search_results.json"):
        """Save search results to file"""
        output_data = {
            'query': query,
            'search_time': str(np.datetime64('now')),
            'total_results': len(results),
            'results': results
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Results saved to: {filename}")


def main():
    """Main function"""
    INDEX_DIR = "./enhanced_faiss_indexes"
    
    # Test queries
    test_queries = [
        "avr (# 27 ce magna,tissue), ascending aortic graft (# 28 gelweave)",
        "chest pain",
        "shortness of breath",
        "fever",
        "abdominal pain"
    ]
    
    try:
        # Create searcher
        logger.info("Initializing Symptom Organ Searcher...")
        searcher = SymptomOrganSearcher(INDEX_DIR)
        
        # Test each query
        for query in test_queries:
            print(f"\n{'='*80}")
            print(f"TESTING QUERY: {query}")
            print(f"{'='*80}")
            
            # Search for similar symptoms
            results = searcher.search_similar_symptoms(query, top_k=3)
            
            # Print results
            searcher.print_search_results(results, query)
            
            # Save results
            filename = f"symptom_search_{query.replace(' ', '_').replace(',', '').replace('(', '').replace(')', '')[:30]}.json"
            searcher.save_results(results, query, filename)
        
        print(f"\n✅ All symptom searches completed!")
        print(f"📁 Results saved to individual JSON files")
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise


if __name__ == "__main__":
    main()
