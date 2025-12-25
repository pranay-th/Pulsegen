"""Crawler agent for documentation websites."""
import requests
import time
from typing import List, Dict, Optional
from urllib.parse import urljoin, urlparse


class CrawlerAgent:
    """Crawls documentation websites and collects raw HTML."""
    
    DEFAULT_HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
    }
    
    def __init__(self, base_url: str, max_pages: int = 100, delay: float = 0.5):
        self.base_url = base_url
        self.max_pages = max_pages
        self.delay = delay
        self.visited: set = set()
        self.raw_pages: List[Dict] = []
        
    def crawl(self, start_url: Optional[str] = None) -> List[Dict]:
        """Crawl documentation starting from base_url."""
        url = start_url or self.base_url
        self._crawl_page(url)
        return self.raw_pages
    
    def _crawl_page(self, url: str) -> None:
        if url in self.visited or len(self.visited) >= self.max_pages:
            return
        if not self._is_same_domain(url):
            return
            
        self.visited.add(url)
        
        try:
            response = requests.get(url, headers=self.DEFAULT_HEADERS, timeout=15)
            
            # Skip pages that are bot challenges or errors
            if response.status_code == 403:
                return
            if 'just a moment' in response.text.lower()[:500]:
                return
                
            response.raise_for_status()
            
            self.raw_pages.append({
                'url': url,
                'html': response.text,
                'status_code': response.status_code
            })
            
            time.sleep(self.delay)
            
            # Extract and crawl links
            links = self._extract_links(response.text, url)
            for link in links:
                if len(self.visited) < self.max_pages:
                    self._crawl_page(link)
                
        except requests.RequestException:
            pass
    
    def _is_same_domain(self, url: str) -> bool:
        base_domain = urlparse(self.base_url).netloc
        url_domain = urlparse(url).netloc
        return base_domain == url_domain
    
    def _extract_links(self, html: str, base_url: str) -> List[str]:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, 'lxml')
        links = []
        
        for a_tag in soup.find_all('a', href=True):
            absolute_url = urljoin(base_url, a_tag['href'])
            if self._is_doc_link(absolute_url):
                links.append(absolute_url)
                
        return links
    
    def _is_doc_link(self, url: str) -> bool:
        path = urlparse(url).path.lower()
        skip_extensions = ['.png', '.jpg', '.gif', '.css', '.js', '.pdf', '.zip']
        return not any(path.endswith(ext) for ext in skip_extensions)
    
    def get_raw_html(self) -> List[Dict]:
        return self.raw_pages
