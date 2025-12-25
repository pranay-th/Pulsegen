"""Cleaner agent for normalizing raw HTML into structured content."""
import re
from typing import List, Dict, Optional
from bs4 import BeautifulSoup
from readability import Document
from core.models import NormalizedPage
from core.utils import compute_content_hash, normalize_text, extract_headings


class CleanerAgent:
    """Normalizes raw HTML content and removes duplicates."""
    
    # Zendesk article container selectors (in priority order)
    ZENDESK_SELECTORS = [
        'article.article',
        '.article-body',
        '.article-content', 
        '.article__body',
        '[data-article-body]',
        '.zendesk-article',
        'article',
    ]
    
    # Elements to remove from Zendesk pages
    ZENDESK_REMOVE_SELECTORS = [
        '.article-sidebar',
        '.article-votes',
        '.article-subscribe',
        '.article-attachments',
        '.article-footer',
        '.breadcrumbs',
        'nav',
        '.navigation',
        '.header',
        '.footer',
        '.share-buttons',
        '.related-articles',
        '.article-relatives',
        'script',
        'style',
        'noscript',
    ]
    
    def __init__(self):
        self.normalized_pages: List[NormalizedPage] = []
        self.seen_hashes: set = set()
    
    def clean(self, raw_pages: List[Dict]) -> List[NormalizedPage]:
        """Clean and deduplicate raw HTML pages."""
        for page in raw_pages:
            normalized = self._normalize_page(page)
            if normalized and normalized.content_hash not in self.seen_hashes:
                self.seen_hashes.add(normalized.content_hash)
                self.normalized_pages.append(normalized)
        
        return self.normalized_pages
    
    def _is_zendesk_page(self, url: str, html: str) -> bool:
        """Detect if page is a Zendesk Help Center page."""
        # URL pattern detection
        if '/hc/' in url:
            return True
        
        # Check for Zendesk metadata in HTML
        html_lower = html.lower()
        zendesk_indicators = [
            'zendesk',
            'data-article-id',
            'class="article-body"',
            'class="article-content"',
        ]
        return any(indicator in html_lower for indicator in zendesk_indicators)
    
    def _extract_zendesk_content(self, html: str) -> tuple[str, str, List[str]]:
        """Extract content from Zendesk Help Center page."""
        soup = BeautifulSoup(html, 'lxml')
        
        # Remove unwanted elements first
        for selector in self.ZENDESK_REMOVE_SELECTORS:
            for elem in soup.select(selector):
                elem.decompose()
        
        # Extract title
        title = ''
        title_elem = soup.select_one('h1.article-title, .article-header h1, article h1, h1')
        if title_elem:
            title = title_elem.get_text(strip=True)
        
        # Try each selector to find article content
        content_elem = None
        for selector in self.ZENDESK_SELECTORS:
            content_elem = soup.select_one(selector)
            if content_elem:
                break
        
        if not content_elem:
            # Fallback to main content area
            content_elem = soup.select_one('main, [role="main"], .main-content')
        
        if not content_elem:
            return '', title, []
        
        # Extract headings from content
        headings = []
        for tag in ['h1', 'h2', 'h3', 'h4']:
            for heading in content_elem.find_all(tag):
                text = heading.get_text(strip=True)
                if text and len(text) > 2:
                    headings.append(text)
        
        # Get text content
        content = content_elem.get_text(separator='\n', strip=True)
        content = normalize_text(content)
        
        return content, title, headings
    
    def _is_valid_content(self, content: str, headings: List[str]) -> bool:
        """Validate that content is meaningful, not just UI chrome."""
        if not content:
            return False
        
        # Minimum content length
        if len(content) < 50:
            return False
        
        # Must have at least one paragraph of reasonable length
        paragraphs = [p for p in content.split('\n') if len(p.strip()) > 30]
        if not paragraphs and not headings:
            return False
        
        # Reject if content is mostly navigation/UI text
        nav_patterns = [
            r'^(home|back|next|previous|menu|search|login|sign in|sign up)\s*$',
            r'^(skip to|go to|jump to)',
        ]
        lines = content.split('\n')
        nav_lines = sum(1 for line in lines if any(re.match(p, line.strip().lower()) for p in nav_patterns))
        if len(lines) > 0 and nav_lines / len(lines) > 0.5:
            return False
        
        return True
    
    def _normalize_page(self, page: Dict) -> NormalizedPage | None:
        url = page.get('url', '')
        html = page.get('html', '')
        
        if not html:
            return None
        
        try:
            # Check if this is a Zendesk page
            is_zendesk = self._is_zendesk_page(url, html)
            
            # Try standard extraction first
            doc = Document(html)
            title = doc.title() or ''
            content_html = doc.summary()
            
            soup = BeautifulSoup(content_html, 'lxml')
            content = soup.get_text(separator='\n', strip=True)
            content = normalize_text(content)
            headings = extract_headings(html)
            
            # If standard extraction failed and this is Zendesk, try fallback
            if (not content or len(content) < 50) and is_zendesk:
                content, zd_title, zd_headings = self._extract_zendesk_content(html)
                if zd_title:
                    title = zd_title
                if zd_headings:
                    headings = zd_headings
            
            # Validate content quality
            if not self._is_valid_content(content, headings):
                return None
            
            return NormalizedPage(
                url=url,
                title=title,
                content=content,
                content_hash=compute_content_hash(content),
                headings=headings
            )
        except Exception:
            return None
    
    def get_normalized_pages(self) -> List[NormalizedPage]:
        return self.normalized_pages
    
    def has_duplicates(self) -> bool:
        return len(self.seen_hashes) < len(self.normalized_pages)
    
    def get_duplicate_count(self) -> int:
        return max(0, len(self.normalized_pages) - len(self.seen_hashes))
