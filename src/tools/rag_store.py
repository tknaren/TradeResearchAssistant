"""
Mini RAG store using in-memory dictionary.
"""
class RAGStore:
    def __init__(self):
        self.store = {}


    def add(self, key, content):
        self.store[key] = content


    def retrieve(self, key):
        return self.store.get(key, None)