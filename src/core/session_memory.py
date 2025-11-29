"""
Session and Memory Management for Trade Research Assistant.
Implements:
- InMemorySessionService for session state management
- MemoryBank for long-term memory storage
- Context compaction for managing large contexts
"""
import json
import hashlib
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from collections import OrderedDict
import threading
import logging

logger = logging.getLogger(__name__)


@dataclass
class Session:
    """Represents a user session with state."""
    session_id: str
    user_id: str
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    state: Dict[str, Any] = field(default_factory=dict)
    conversation_history: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def update_access(self):
        self.last_accessed = datetime.now()
    
    def add_to_history(self, role: str, content: str, metadata: Optional[Dict] = None):
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        })
        self.update_access()
    
    def get_recent_history(self, n: int = 10) -> List[Dict]:
        return self.conversation_history[-n:]
    
    def set_state(self, key: str, value: Any):
        self.state[key] = value
        self.update_access()
    
    def get_state(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)
    
    def to_dict(self) -> Dict:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "state": self.state,
            "conversation_history": self.conversation_history,
            "metadata": self.metadata
        }


class InMemorySessionService:
    """
    In-memory session management service.
    Provides session creation, retrieval, and state management.
    Thread-safe implementation.
    """
    
    def __init__(self, session_timeout_minutes: int = 60, max_sessions: int = 1000):
        self._sessions: Dict[str, Session] = {}
        self._user_sessions: Dict[str, List[str]] = {}  # user_id -> [session_ids]
        self._lock = threading.RLock()
        self._timeout = timedelta(minutes=session_timeout_minutes)
        self._max_sessions = max_sessions
        logger.info(f"SessionService initialized (timeout={session_timeout_minutes}min, max={max_sessions})")
    
    def _generate_session_id(self, user_id: str) -> str:
        timestamp = datetime.now().isoformat()
        unique_str = f"{user_id}-{timestamp}"
        return hashlib.sha256(unique_str.encode()).hexdigest()[:16]
    
    def _cleanup_expired(self):
        """Remove expired sessions."""
        now = datetime.now()
        expired = [
            sid for sid, session in self._sessions.items()
            if now - session.last_accessed > self._timeout
        ]
        for sid in expired:
            self._remove_session(sid)
        if expired:
            logger.info(f"Cleaned up {len(expired)} expired sessions")
    
    def _remove_session(self, session_id: str):
        """Remove a session."""
        if session_id in self._sessions:
            session = self._sessions[session_id]
            user_id = session.user_id
            del self._sessions[session_id]
            if user_id in self._user_sessions:
                self._user_sessions[user_id] = [
                    s for s in self._user_sessions[user_id] if s != session_id
                ]
    
    def create_session(self, user_id: str, metadata: Optional[Dict] = None) -> Session:
        """Create a new session for a user."""
        with self._lock:
            self._cleanup_expired()
            
            # Enforce max sessions
            if len(self._sessions) >= self._max_sessions:
                # Remove oldest session
                oldest_sid = min(self._sessions, key=lambda s: self._sessions[s].last_accessed)
                self._remove_session(oldest_sid)
            
            session_id = self._generate_session_id(user_id)
            session = Session(
                session_id=session_id,
                user_id=user_id,
                metadata=metadata or {}
            )
            
            self._sessions[session_id] = session
            if user_id not in self._user_sessions:
                self._user_sessions[user_id] = []
            self._user_sessions[user_id].append(session_id)
            
            logger.info(f"Created session {session_id} for user {user_id}")
            return session
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """Retrieve a session by ID."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.update_access()
            return session
    
    def get_or_create_session(self, user_id: str, session_id: Optional[str] = None) -> Session:
        """Get existing session or create new one."""
        with self._lock:
            if session_id and session_id in self._sessions:
                session = self._sessions[session_id]
                session.update_access()
                return session
            return self.create_session(user_id)
    
    def get_user_sessions(self, user_id: str) -> List[Session]:
        """Get all sessions for a user."""
        with self._lock:
            session_ids = self._user_sessions.get(user_id, [])
            return [self._sessions[sid] for sid in session_ids if sid in self._sessions]
    
    def update_session_state(self, session_id: str, key: str, value: Any) -> bool:
        """Update a specific state key in a session."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.set_state(key, value)
                return True
            return False
    
    def add_conversation_turn(
        self, 
        session_id: str, 
        role: str, 
        content: str,
        metadata: Optional[Dict] = None
    ) -> bool:
        """Add a conversation turn to session history."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.add_to_history(role, content, metadata)
                return True
            return False
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        with self._lock:
            if session_id in self._sessions:
                self._remove_session(session_id)
                logger.info(f"Deleted session {session_id}")
                return True
            return False
    
    def get_stats(self) -> Dict:
        """Get session service statistics."""
        with self._lock:
            return {
                "total_sessions": len(self._sessions),
                "total_users": len(self._user_sessions),
                "max_sessions": self._max_sessions,
                "timeout_minutes": self._timeout.total_seconds() / 60
            }


@dataclass
class MemoryEntry:
    """A single memory entry."""
    key: str
    content: Any
    memory_type: str  # "fact", "preference", "result", "context"
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    metadata: Dict = field(default_factory=dict)
    
    def access(self):
        self.last_accessed = datetime.now()
        self.access_count += 1


class MemoryBank:
    """
    Long-term memory storage for agents.
    Supports different memory types and retrieval patterns.
    """
    
    def __init__(self, max_entries: int = 10000):
        self._memories: Dict[str, MemoryEntry] = OrderedDict()
        self._type_index: Dict[str, List[str]] = {}  # memory_type -> [keys]
        self._user_index: Dict[str, List[str]] = {}  # user_id -> [keys]
        self._lock = threading.RLock()
        self._max_entries = max_entries
        logger.info(f"MemoryBank initialized (max_entries={max_entries})")
    
    def _generate_key(self, content: Any, user_id: Optional[str] = None) -> str:
        content_str = json.dumps(content, sort_keys=True, default=str)
        key_str = f"{user_id or 'global'}-{content_str}"
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]
    
    def _evict_lru(self, count: int = 1):
        """Evict least recently used entries."""
        entries = sorted(
            self._memories.items(),
            key=lambda x: (x[1].access_count, x[1].last_accessed)
        )
        for key, _ in entries[:count]:
            self.delete(key)
    
    def store(
        self,
        content: Any,
        memory_type: str = "fact",
        key: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> str:
        """Store a memory entry."""
        with self._lock:
            if len(self._memories) >= self._max_entries:
                self._evict_lru(max(1, self._max_entries // 10))
            
            key = key or self._generate_key(content, user_id)
            entry = MemoryEntry(
                key=key,
                content=content,
                memory_type=memory_type,
                metadata=metadata or {}
            )
            
            if user_id:
                entry.metadata["user_id"] = user_id
            
            self._memories[key] = entry
            
            # Update indexes
            if memory_type not in self._type_index:
                self._type_index[memory_type] = []
            self._type_index[memory_type].append(key)
            
            if user_id:
                if user_id not in self._user_index:
                    self._user_index[user_id] = []
                self._user_index[user_id].append(key)
            
            logger.debug(f"Stored memory: {key} (type={memory_type})")
            return key
    
    def retrieve(self, key: str) -> Optional[Any]:
        """Retrieve a memory by key."""
        with self._lock:
            entry = self._memories.get(key)
            if entry:
                entry.access()
                return entry.content
            return None
    
    def retrieve_by_type(self, memory_type: str, limit: int = 100) -> List[Any]:
        """Retrieve all memories of a specific type."""
        with self._lock:
            keys = self._type_index.get(memory_type, [])
            results = []
            for key in keys[-limit:]:
                entry = self._memories.get(key)
                if entry:
                    entry.access()
                    results.append(entry.content)
            return results
    
    def retrieve_by_user(self, user_id: str, limit: int = 100) -> List[Any]:
        """Retrieve all memories for a user."""
        with self._lock:
            keys = self._user_index.get(user_id, [])
            results = []
            for key in keys[-limit:]:
                entry = self._memories.get(key)
                if entry:
                    entry.access()
                    results.append(entry.content)
            return results
    
    def search(self, query: str, memory_type: Optional[str] = None, limit: int = 10) -> List[Any]:
        """Simple keyword search in memory content."""
        with self._lock:
            results = []
            query_lower = query.lower()
            
            keys_to_search = (
                self._type_index.get(memory_type, []) if memory_type 
                else list(self._memories.keys())
            )
            
            for key in keys_to_search:
                entry = self._memories.get(key)
                if entry:
                    content_str = json.dumps(entry.content, default=str).lower()
                    if query_lower in content_str:
                        entry.access()
                        results.append(entry.content)
                        if len(results) >= limit:
                            break
            
            return results
    
    def delete(self, key: str) -> bool:
        """Delete a memory entry."""
        with self._lock:
            if key in self._memories:
                entry = self._memories[key]
                del self._memories[key]
                
                # Update indexes
                if entry.memory_type in self._type_index:
                    self._type_index[entry.memory_type] = [
                        k for k in self._type_index[entry.memory_type] if k != key
                    ]
                
                user_id = entry.metadata.get("user_id")
                if user_id and user_id in self._user_index:
                    self._user_index[user_id] = [
                        k for k in self._user_index[user_id] if k != key
                    ]
                
                return True
            return False
    
    def get_stats(self) -> Dict:
        """Get memory bank statistics."""
        with self._lock:
            type_counts = {t: len(keys) for t, keys in self._type_index.items()}
            return {
                "total_entries": len(self._memories),
                "max_entries": self._max_entries,
                "types": type_counts,
                "users": len(self._user_index)
            }


class ContextCompactor:
    """
    Context engineering utility for managing large contexts.
    Implements summarization and windowing strategies.
    """
    
    def __init__(self, max_tokens: int = 4000):
        self.max_tokens = max_tokens
        logger.info(f"ContextCompactor initialized (max_tokens={max_tokens})")
    
    def estimate_tokens(self, text: str) -> int:
        """Rough token estimation (words * 1.3)."""
        return int(len(text.split()) * 1.3)
    
    def compact_conversation(
        self, 
        history: List[Dict], 
        keep_recent: int = 5
    ) -> List[Dict]:
        """
        Compact conversation history to fit within token limits.
        Keeps recent messages and summarizes older ones.
        """
        if not history:
            return []
        
        total_tokens = sum(self.estimate_tokens(str(h.get("content", ""))) for h in history)
        
        if total_tokens <= self.max_tokens:
            return history
        
        # Keep most recent messages
        recent = history[-keep_recent:]
        older = history[:-keep_recent]
        
        if not older:
            return recent
        
        # Summarize older messages
        summary_parts = []
        for msg in older:
            role = msg.get("role", "unknown")
            content = str(msg.get("content", ""))[:200]  # Truncate long content
            summary_parts.append(f"[{role}]: {content}")
        
        summary = {
            "role": "system",
            "content": f"[Previous conversation summary]\n" + "\n".join(summary_parts[:10]),
            "metadata": {"is_summary": True}
        }
        
        logger.debug(f"Compacted {len(older)} older messages into summary")
        return [summary] + recent
    
    def compact_data_context(self, data: Dict, priority_keys: List[str] = None) -> Dict:
        """
        Compact data context by keeping priority keys and summarizing others.
        """
        if not data:
            return {}
        
        priority_keys = priority_keys or []
        result = {}
        
        # Always include priority keys
        for key in priority_keys:
            if key in data:
                result[key] = data[key]
        
        # Add other keys with truncation
        for key, value in data.items():
            if key in result:
                continue
            
            if isinstance(value, list) and len(value) > 10:
                result[key] = value[:5] + ["..."] + value[-5:]
            elif isinstance(value, str) and len(value) > 500:
                result[key] = value[:250] + "..." + value[-250:]
            else:
                result[key] = value
        
        return result
    
    def create_windowed_context(
        self, 
        items: List[Any], 
        window_size: int = 100,
        overlap: int = 10
    ) -> List[List[Any]]:
        """
        Create overlapping windows for large datasets.
        Useful for processing large trade histories.
        """
        if len(items) <= window_size:
            return [items]
        
        windows = []
        start = 0
        while start < len(items):
            end = min(start + window_size, len(items))
            windows.append(items[start:end])
            start += window_size - overlap
        
        logger.debug(f"Created {len(windows)} windows from {len(items)} items")
        return windows
