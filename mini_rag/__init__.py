"""mini_rag — استرجاع نصوص محلية بـ TF-IDF بدون أي مكتبة خارجية."""

from .index import Document, Hit, TfidfIndex, tokenize

__all__ = ["Document", "Hit", "TfidfIndex", "tokenize"]
__version__ = "1.0.0"
