import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
import os

class EmbeddingRetriever:
    def __init__(self, collection_name: str = "financial_data"):
        """
        Initialize the embedding retriever with ChromaDB.
        
        Args:
            collection_name: Name of the ChromaDB collection
        """
        self.client = chromadb.PersistentClient(
            path="./chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Create or get collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        Add documents to the collection with embeddings.
        
        Args:
            documents: List of document dictionaries with 'id', 'text', and 'metadata'
        """
        if not documents:
            return
            
        ids = [doc['id'] for doc in documents]
        texts = [doc['text'] for doc in documents]
        metadatas = [doc['metadata'] for doc in documents]
        
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
    
    def retrieve_similar_documents(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Retrieve similar documents based on query.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            
        Returns:
            Dictionary containing matches with scores
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        formatted_results = {
            'matches': []
        }
        
        if results['ids'] and results['ids'][0]:
            for i, (doc_id, distance, metadata, document) in enumerate(zip(
                results['ids'][0],
                results['distances'][0],
                results['metadatas'][0],
                results['documents'][0]
            )):
                formatted_results['matches'].append({
                    'id': doc_id,
                    'score': 1 - distance,  # Convert distance to similarity score
                    'metadata': metadata,
                    'text': document
                })
        
        return formatted_results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        count = self.collection.count()
        return {
            'total_documents': count,
            'collection_name': self.collection.name
        }

# Global instance
retriever = EmbeddingRetriever()

def retrieve_similar_documents(query: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Convenience function to retrieve similar documents.
    
    Args:
        query: Search query
        top_k: Number of top results
        
    Returns:
        Dictionary containing matches
    """
    return retriever.retrieve_similar_documents(query, top_k)

def initialize_embeddings():
    """
    Initialize the embedding system with sample data.
    """
    from data_processing import load_all_data
    
    # Load and process data
    documents = load_all_data()
    
    if documents:
        # Add to collection
        retriever.add_documents(documents)
        print(f"Added {len(documents)} documents to the collection")
    else:
        print("No documents found to add")

if __name__ == "__main__":
    initialize_embeddings()
