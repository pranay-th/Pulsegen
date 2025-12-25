"""Utility functions for module extraction."""
import hashlib
from typing import List, Set


def compute_content_hash(content: str) -> str:
    """Compute SHA256 hash of content for deduplication."""
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def normalize_text(text: str) -> str:
    """Normalize text by removing extra whitespace."""
    lines = text.split('\n')
    normalized_lines = [' '.join(line.split()) for line in lines]
    return '\n'.join(line for line in normalized_lines if line.strip())


def extract_headings(html_content: str) -> List[str]:
    """Extract heading text from HTML content."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html_content, 'lxml')
    headings = []
    for tag in ['h1', 'h2', 'h3', 'h4']:
        for heading in soup.find_all(tag):
            text = heading.get_text(strip=True)
            if text:
                headings.append(text)
    return headings


def deduplicate_by_hash(items: List[dict], hash_key: str) -> List[dict]:
    """Remove duplicate items based on hash key."""
    seen: Set[str] = set()
    unique = []
    for item in items:
        h = item.get(hash_key)
        if h and h not in seen:
            seen.add(h)
            unique.append(item)
    return unique


def is_grounded(description: str, source_content: List[str]) -> bool:
    """Check if description has minimal grounding in source content."""
    if not description:
        return False
    if not source_content:
        return True  # No source to check against, accept the description
    
    combined_source = ' '.join(source_content).lower()
    words = [w for w in description.lower().split() if len(w) > 3]
    
    if not words:
        return True  # Short descriptions are acceptable
    
    # Check if any significant word appears in source
    grounded_words = sum(1 for w in words if w in combined_source)
    
    # Very relaxed: at least 1 word or 20% must be grounded
    return grounded_words >= 1 or grounded_words / len(words) >= 0.2
