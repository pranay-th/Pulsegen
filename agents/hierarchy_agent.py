"""Hierarchy agent for inferring product capability modules from documentation."""
import re
from typing import List, Dict, Set, Optional, Tuple
from collections import defaultdict, Counter
from urllib.parse import urlparse
from core.models import NormalizedPage, ModuleCandidate
from agents.archetype_agent import DocArchetype, ArchetypeResult


# Archetype-specific eligibility configuration
ARCHETYPE_CONFIG = {
    DocArchetype.SAAS_FEATURE: {
        'min_pages': 1,
        'allows_modules': True,
        'blacklist': [
            r'\bwelcome\b', r'\bonboarding\b', r'\bgetting\s+started\b',
            r'\bui\s+navigation\b', r'\bquick\s+start\b',
        ],
        'abstraction': 'capability',
    },
    DocArchetype.HOWTO_GUIDE: {
        'min_pages': 0,
        'allows_modules': False,
        'blacklist': [r'.*'],
        'abstraction': 'task',
    },
    DocArchetype.API_REFERENCE: {
        'min_pages': 2,
        'allows_modules': True,
        'blacklist': [
            r'^(get|post|put|delete|patch)\s+/',
            r'\bendpoint\b', r'\bparameter\b', r'\bfield\b', r'\bschema\b',
            r'/v\d+/', r'/api/',
        ],
        'abstraction': 'domain',
    },
    DocArchetype.CLI_REFERENCE: {
        'min_pages': 2,
        'allows_modules': True,
        'blacklist': [
            r'^--\w+', r'^-[a-z]$',
            r'\bflag\b', r'\bcommand\b',
            r'\benv\s+var', r'\benvironment\s+variable\b',
            r'\bsynopsis\b', r'\busage:\b',
        ],
        'abstraction': 'concept',
    },
    DocArchetype.CONFIG_SETTINGS: {
        'min_pages': 2,
        'allows_modules': True,
        'blacklist': [
            r'\bsingle\s+setting\b', r'\bflag\b', r'\bparameter\b',
            r'\bdefault\s+value\b', r'\bset\s+to\b',
        ],
        'abstraction': 'feature_area',
    },
    DocArchetype.KNOWLEDGE_BASE: {
        'min_pages': 3,
        'allows_modules': True,
        'blacklist': [
            r'^q:', r'\bfaq\b', r'\bquestion\b', r'\banswer\b',
        ],
        'abstraction': 'theme',
    },
    DocArchetype.UNKNOWN: {
        'min_pages': 1,
        'allows_modules': True,
        'blacklist': [],
        'abstraction': 'general',
    },
}


class HierarchyAgent:
    """Infers product capability modules from documentation pages."""
    
    BASE_BLACKLIST = [
        r'\bhelp center\b', r'\boverview screen\b',
        r'\bstep\s*\d', r'\bchart types?\b', r'\bredirect url',
        r'\bglossary\b', r'\brelease notes?\b', r'\bchangelog\b',
        r"\bwhat'?s new\b",
        r'\btroubleshoot', r'\bcontact\b', r'\bsupport\b', r'\bpricing\b',
        r'\bterms\b', r'\bprivacy\b', r'\blegal\b', r'\babout us\b',
        r'^\d+\.?\s', r'^[a-z]\.\s',
        r'\bsign up\b', r'\bsign in\b', r'\blogin\b', r'\blogout\b',
        r'\bissue\s+\d', r'\berror\b', r'\bunexpected\b',
    ]
    
    # Cross-archetype contamination patterns (Req 8.3)
    # These patterns are characteristic of specific archetypes and should NOT
    # appear in modules from other archetypes
    CROSS_ARCHETYPE_PATTERNS = {
        DocArchetype.API_REFERENCE: [
            r'\b(GET|POST|PUT|DELETE|PATCH)\s+/',  # HTTP methods with paths
            r'/v\d+/',  # API versioning
            r'\bendpoint\b',
            r'\brequest\s+body\b',
            r'\bresponse\s+body\b',
            r'\bstatus\s+code\b',
            r'\b\d{3}\s+(ok|created|accepted|error)\b',  # HTTP status codes
        ],
        DocArchetype.CLI_REFERENCE: [
            r'\s--[a-z][\w-]+',  # Long flags
            r'\s-[a-z]\s',  # Short flags
            r'\benv\s+var\b',
            r'\benvironment\s+variable\b',
            r'\busage:\s',
            r'\bsynopsis\b',
            r'^\s*\$\s+\w+',  # Shell prompts
        ],
        DocArchetype.CONFIG_SETTINGS: [
            r'\bdefault\s*[:=]\s*',
            r'\btype:\s*(string|int|bool|float)',
            r'\brequired:\s*(true|false)',
        ],
        DocArchetype.KNOWLEDGE_BASE: [
            r'^q:\s',
            r'^a:\s',
            r'\bfrequently\s+asked\b',
        ],
        DocArchetype.HOWTO_GUIDE: [
            r'^step\s*\d+',
            r'\bfollow\s+these\s+steps\b',
            r'\bfirst,?\s.*\bthen,?\s',
        ],
    }
    
    ARCHETYPE_BLACKLISTS = {
        DocArchetype.SAAS_FEATURE: [
            r'\bhow to\b', r'\bsetting\b', r'\bsetup\b', r'\binstall',
            r'\bconfigur', r'\bcustomize\b', r'\bmodify\b',
        ],
        DocArchetype.API_REFERENCE: [
            r'^(get|post|put|delete|patch)\s+/', r'\bendpoint\b',
            r'\bparameter\b', r'\bfield\b', r'\bschema\b', r'\brequest\b',
            r'\bresponse\b', r'\bheader\b', r'\bbody\b',
        ],
        DocArchetype.CLI_REFERENCE: [
            r'^--\w+', r'^-[a-z]$', r'\bflag\b', r'\bcommand\b',
            r'\benv\s+var', r'\benvironment\s+variable\b', r'\boption\b',
            r'\bsynopsis\b', r'\busage:\b',
        ],
        DocArchetype.CONFIG_SETTINGS: [
            r'\bsingle\s+setting\b', r'\bflag\b', r'\bparameter\b',
            r'\bdefault\s+value\b', r'\bset\s+to\b',
        ],
        DocArchetype.KNOWLEDGE_BASE: [
            r'^q:', r'\bquestion\b', r'\banswer\b',
        ],
        DocArchetype.HOWTO_GUIDE: [
            r'.*',
        ],
    }
    
    ARCHETYPE_KEYWORDS = {
        DocArchetype.SAAS_FEATURE: [
            'management', 'analytics', 'reporting', 'integration', 'automation',
            'workflow', 'security', 'compliance', 'optimization', 'discovery',
            'tracking', 'monitoring', 'governance', 'provisioning', 'onboarding',
            'offboarding', 'renewal', 'license', 'spend', 'usage', 'vendor',
            'contract', 'approval', 'request', 'access', 'application', 'user',
        ],
        DocArchetype.API_REFERENCE: [
            'authentication', 'authorization', 'resources', 'objects', 'entities',
            'collections', 'operations', 'webhooks', 'events', 'subscriptions',
        ],
        DocArchetype.CLI_REFERENCE: [
            'container', 'image', 'network', 'volume', 'service', 'cluster',
            'deployment', 'configuration', 'registry', 'build', 'runtime',
        ],
        DocArchetype.CONFIG_SETTINGS: [
            'configuration', 'settings', 'preferences', 'options', 'environment',
        ],
        DocArchetype.KNOWLEDGE_BASE: [
            'troubleshooting', 'common issues', 'best practices', 'tips',
        ],
    }
    
    def __init__(self, min_pages_per_module: int = 1, max_modules: int = 10):
        self.min_pages_per_module = min_pages_per_module
        self.max_modules = max_modules
        self.module_candidates: List[ModuleCandidate] = []
        self.archetype: Optional[DocArchetype] = None
        self.archetype_result: Optional[ArchetypeResult] = None
        self.blacklist_patterns: List[str] = list(self.BASE_BLACKLIST)
        self.capability_keywords: List[str] = self.ARCHETYPE_KEYWORDS.get(
            DocArchetype.SAAS_FEATURE, []
        )
        self.demoted_howto_content: List[Tuple[str, NormalizedPage]] = []

    def set_archetype(self, archetype_result: ArchetypeResult):
        """Configure agent based on detected archetype."""
        self.archetype = archetype_result.primary
        self.archetype_result = archetype_result
        config = ARCHETYPE_CONFIG.get(self.archetype, ARCHETYPE_CONFIG[DocArchetype.UNKNOWN])
        archetype_min_pages = config.get('min_pages', 1)
        self.min_pages_per_module = max(self.min_pages_per_module, archetype_min_pages)
        self.blacklist_patterns = list(self.BASE_BLACKLIST)
        self.blacklist_patterns.extend(config.get('blacklist', []))
        if self.archetype in self.ARCHETYPE_BLACKLISTS:
            self.blacklist_patterns.extend(self.ARCHETYPE_BLACKLISTS[self.archetype])
        self.capability_keywords = self.ARCHETYPE_KEYWORDS.get(
            self.archetype, 
            self.ARCHETYPE_KEYWORDS[DocArchetype.SAAS_FEATURE]
        )

    def infer_hierarchy(self, pages: List[NormalizedPage]) -> List[ModuleCandidate]:
        """Infer product capability modules from pages."""
        if self.archetype:
            config = ARCHETYPE_CONFIG.get(self.archetype, ARCHETYPE_CONFIG[DocArchetype.UNKNOWN])
            if not config.get('allows_modules', True):
                if self.archetype == DocArchetype.HOWTO_GUIDE:
                    self._demote_howto_pages(pages)
                return []
        
        concept_pages = self._extract_concepts(pages)
        capability_groups = self._consolidate_capabilities(concept_pages, pages)
        capability_groups = self._apply_archetype_rules(capability_groups, pages)
        
        for capability, page_indices in capability_groups.items():
            if len(page_indices) >= self.min_pages_per_module:
                candidate = self._create_capability_candidate(
                    capability, 
                    [pages[i] for i in page_indices]
                )
                if candidate and self._is_module_eligible(candidate.name):
                    self.module_candidates.append(candidate)
        
        # Apply archetype template filtering (Req 8.1, 8.2)
        self.module_candidates = self._apply_archetype_template(self.module_candidates)
        
        # Apply cross-archetype contamination prevention (Req 8.3)
        self.module_candidates = self._filter_cross_archetype_contamination(self.module_candidates)
        
        if len(self.module_candidates) > self.max_modules:
            self.module_candidates = self._merge_to_target()
        
        return self.module_candidates
    
    def _demote_howto_pages(self, pages: List[NormalizedPage]) -> None:
        """Demote How-To pages to potential submodule content (Req 3.2, 3.3)."""
        for page in pages:
            related_capability = self._find_related_capability(page)
            if related_capability:
                self.demoted_howto_content.append((related_capability, page))
    
    def _find_related_capability(self, page: NormalizedPage) -> Optional[str]:
        """Find the capability that a How-To page relates to."""
        content_lower = page.content.lower()
        title_lower = page.title.lower()
        
        for keyword in self.ARCHETYPE_KEYWORDS.get(DocArchetype.SAAS_FEATURE, []):
            if keyword in content_lower or keyword in title_lower:
                return keyword.title()
        
        path = urlparse(page.url).path.lower()
        for keyword in self.ARCHETYPE_KEYWORDS.get(DocArchetype.SAAS_FEATURE, []):
            if keyword in path:
                return keyword.title()
        
        return None
    
    def get_demoted_howto_content(self) -> List[Tuple[str, NormalizedPage]]:
        """Get How-To content demoted to submodule level."""
        return self.demoted_howto_content
    
    def attach_howto_as_submodules(self, modules: List[ModuleCandidate]) -> List[ModuleCandidate]:
        """Attach demoted How-To content as submodules (Req 3.2)."""
        if not self.demoted_howto_content:
            return modules
        
        capability_to_module: Dict[str, ModuleCandidate] = {}
        for module in modules:
            capability_to_module[module.name.lower()] = module
        
        for capability, page in self.demoted_howto_content:
            capability_lower = capability.lower()
            matching_module = None
            for module_name, module in capability_to_module.items():
                if capability_lower in module_name or module_name in capability_lower:
                    matching_module = module
                    break
            
            if matching_module:
                if page.url not in matching_module.source_pages:
                    matching_module.source_pages.append(page.url)
                    matching_module.extracted_content.append(page.content)
                    for heading in page.headings:
                        if heading not in matching_module.headings:
                            matching_module.headings.append(heading)
        
        return modules

    def _apply_archetype_template(self, candidates: List[ModuleCandidate]) -> List[ModuleCandidate]:
        """
        Apply archetype-specific extraction template to filter modules (Req 8.1, 8.2).
        
        This method enforces module eligibility rules by applying blacklist patterns
        from the archetype configuration before emitting any module.
        
        Args:
            candidates: List of module candidates to filter
            
        Returns:
            Filtered list of module candidates that pass template rules
        """
        if not self.archetype:
            return candidates
        
        config = ARCHETYPE_CONFIG.get(self.archetype, ARCHETYPE_CONFIG[DocArchetype.UNKNOWN])
        blacklist_patterns = config.get('blacklist', [])
        
        # Also include archetype-specific blacklists
        archetype_blacklist = self.ARCHETYPE_BLACKLISTS.get(self.archetype, [])
        all_patterns = blacklist_patterns + archetype_blacklist
        
        filtered_candidates: List[ModuleCandidate] = []
        
        for candidate in candidates:
            # Check module name against blacklist patterns
            name_lower = candidate.name.lower()
            is_blacklisted = False
            
            for pattern in all_patterns:
                if re.search(pattern, name_lower):
                    is_blacklisted = True
                    break
            
            if is_blacklisted:
                continue
            
            # Check headings against blacklist patterns
            filtered_headings = []
            for heading in candidate.headings:
                heading_lower = heading.lower()
                heading_blacklisted = False
                for pattern in all_patterns:
                    if re.search(pattern, heading_lower):
                        heading_blacklisted = True
                        break
                if not heading_blacklisted:
                    filtered_headings.append(heading)
            
            # Update candidate with filtered headings
            candidate.headings = filtered_headings
            filtered_candidates.append(candidate)
        
        return filtered_candidates
    
    def _filter_cross_archetype_contamination(self, candidates: List[ModuleCandidate]) -> List[ModuleCandidate]:
        """
        Filter modules that contain content patterns from other archetypes (Req 8.3).
        
        This prevents cross-archetype contamination, e.g., CLI flags appearing
        in SaaS modules or API endpoints appearing in CLI modules.
        
        Args:
            candidates: List of module candidates to filter
            
        Returns:
            Filtered list of module candidates without cross-archetype contamination
        """
        if not self.archetype:
            return candidates
        
        # Get patterns from OTHER archetypes (not the current one)
        other_archetype_patterns: List[Tuple[DocArchetype, str]] = []
        for archetype, patterns in self.CROSS_ARCHETYPE_PATTERNS.items():
            if archetype != self.archetype:
                for pattern in patterns:
                    other_archetype_patterns.append((archetype, pattern))
        
        filtered_candidates: List[ModuleCandidate] = []
        
        for candidate in candidates:
            # Check module name for contamination
            name_lower = candidate.name.lower()
            is_contaminated = False
            
            for other_archetype, pattern in other_archetype_patterns:
                if re.search(pattern, name_lower, re.IGNORECASE | re.MULTILINE):
                    is_contaminated = True
                    break
            
            if is_contaminated:
                continue
            
            # Check headings for contamination
            contaminated_headings = set()
            for heading in candidate.headings:
                heading_lower = heading.lower()
                for other_archetype, pattern in other_archetype_patterns:
                    if re.search(pattern, heading_lower, re.IGNORECASE | re.MULTILINE):
                        contaminated_headings.add(heading)
                        break
            
            # Remove contaminated headings
            candidate.headings = [h for h in candidate.headings if h not in contaminated_headings]
            
            # Check extracted content for heavy contamination
            # Only filter if contamination is significant (more than 3 matches)
            total_contamination_count = 0
            for content in candidate.extracted_content:
                content_lower = content.lower()
                for other_archetype, pattern in other_archetype_patterns:
                    matches = re.findall(pattern, content_lower, re.IGNORECASE | re.MULTILINE)
                    total_contamination_count += len(matches)
            
            # If content is heavily contaminated, skip this candidate
            # Threshold: more than 5 contamination matches indicates wrong archetype
            if total_contamination_count > 5:
                continue
            
            filtered_candidates.append(candidate)
        
        return filtered_candidates
    
    def _check_module_for_contamination(self, candidate: ModuleCandidate, archetype: DocArchetype) -> bool:
        """
        Check if a module candidate contains patterns from a specific archetype.
        
        Args:
            candidate: Module candidate to check
            archetype: Archetype to check patterns against
            
        Returns:
            True if contamination is detected, False otherwise
        """
        patterns = self.CROSS_ARCHETYPE_PATTERNS.get(archetype, [])
        
        # Check module name
        name_lower = candidate.name.lower()
        for pattern in patterns:
            if re.search(pattern, name_lower, re.IGNORECASE | re.MULTILINE):
                return True
        
        # Check headings
        for heading in candidate.headings:
            heading_lower = heading.lower()
            for pattern in patterns:
                if re.search(pattern, heading_lower, re.IGNORECASE | re.MULTILINE):
                    return True
        
        return False

    def _apply_archetype_rules(
        self, 
        capability_groups: Dict[str, List[int]], 
        pages: List[NormalizedPage]
    ) -> Dict[str, List[int]]:
        """Apply archetype-specific filtering rules."""
        if not self.archetype:
            return capability_groups
        
        filtered_groups: Dict[str, List[int]] = {}
        
        for capability, page_indices in capability_groups.items():
            if not self._is_module_eligible(capability):
                continue
            
            filtered_indices = []
            for idx in page_indices:
                page = pages[idx]
                if self._is_page_eligible_for_archetype(page):
                    filtered_indices.append(idx)
            
            if filtered_indices:
                filtered_groups[capability] = filtered_indices
        
        return filtered_groups
    
    def _is_page_eligible_for_archetype(self, page: NormalizedPage) -> bool:
        """Check if page is eligible for module extraction based on archetype."""
        if not self.archetype:
            return True
        
        if self.archetype == DocArchetype.API_REFERENCE:
            if self._is_single_endpoint_page(page):
                return False
        
        if self.archetype == DocArchetype.CLI_REFERENCE:
            if self._is_reference_heavy_page(page):
                return False
        
        if self.archetype == DocArchetype.CONFIG_SETTINGS:
            if self._is_single_setting_page(page):
                return False
        
        if self.archetype == DocArchetype.KNOWLEDGE_BASE:
            if self._is_single_qa_page(page):
                return False
        
        return True

    def _is_single_endpoint_page(self, page: NormalizedPage) -> bool:
        """Check if page documents a single API endpoint (Req 4.3)."""
        title_lower = page.title.lower()
        
        http_methods = ['get', 'post', 'put', 'delete', 'patch']
        for method in http_methods:
            if re.search(rf'\b{method}\s+/', title_lower):
                return True
        
        endpoint_patterns = [
            r'\b(GET|POST|PUT|DELETE|PATCH)\s+/\S+',
            r'/v\d+/\w+',
            r'/api/\w+',
        ]
        endpoint_count = 0
        for pattern in endpoint_patterns:
            endpoint_count += len(re.findall(pattern, page.content))
        
        if endpoint_count == 1 and len(page.content) < 2000:
            return True
        
        return False
    
    def _is_reference_heavy_page(self, page: NormalizedPage) -> bool:
        """Check if page is reference-heavy without abstraction (Req 5.3)."""
        content_lower = page.content.lower()
        
        flag_patterns = [r'--\w+', r'\s-[a-z]\s', r'\bflag\b', r'\boption\b']
        flag_count = 0
        for pattern in flag_patterns:
            flag_count += len(re.findall(pattern, content_lower))
        
        abstract_terms = ['overview', 'concept', 'introduction', 'guide', 'about']
        abstract_count = sum(1 for term in abstract_terms if term in content_lower)
        
        if flag_count > 5 and abstract_count == 0:
            return True
        
        return False
    
    def _is_single_setting_page(self, page: NormalizedPage) -> bool:
        """Check if page documents a single setting (Req 6.2)."""
        content_lower = page.content.lower()
        
        setting_patterns = [
            r'\bsetting\b', r'\bparameter\b',
            r'\bconfiguration\s+option\b', r'\bdefault\s*[:=]',
        ]
        setting_count = 0
        for pattern in setting_patterns:
            setting_count += len(re.findall(pattern, content_lower))
        
        if setting_count <= 1 and len(page.content) < 1500:
            return True
        
        return False
    
    def _is_single_qa_page(self, page: NormalizedPage) -> bool:
        """Check if page contains a single Q&A pair (Req 7.2)."""
        content_lower = page.content.lower()
        
        qa_patterns = [r'\bq:\s', r'\ba:\s', r'\bquestion\b', r'\banswer\b', r'\?$']
        qa_count = 0
        for pattern in qa_patterns:
            qa_count += len(re.findall(pattern, content_lower, re.MULTILINE))
        
        if qa_count <= 2 and len(page.content) < 1500:
            return True
        
        return False
    
    def _is_module_eligible(self, name: str) -> bool:
        """Check if module name is eligible based on archetype rules."""
        name_lower = name.lower()
        
        if self.archetype:
            config = ARCHETYPE_CONFIG.get(self.archetype, ARCHETYPE_CONFIG[DocArchetype.UNKNOWN])
            for pattern in config.get('blacklist', []):
                if re.search(pattern, name_lower):
                    return False
        
        archetype_blacklist = self.ARCHETYPE_BLACKLISTS.get(self.archetype, [])
        for pattern in archetype_blacklist:
            if re.search(pattern, name_lower):
                return False
        
        if self.archetype == DocArchetype.CLI_REFERENCE:
            if re.match(r'^[a-z]+$', name_lower) and len(name_lower) < 15:
                return False
        
        if self.archetype == DocArchetype.API_REFERENCE:
            if '/' in name or name_lower.startswith(('get', 'post', 'put', 'delete')):
                return False
        
        return True

    def _extract_concepts(self, pages: List[NormalizedPage]) -> Dict[int, Set[str]]:
        """Extract capability concepts from each page."""
        concept_pages: Dict[int, Set[str]] = {}
        
        for i, page in enumerate(pages):
            concepts = set()
            
            for heading in page.headings:
                if not self._is_blacklisted(heading):
                    concept = self._normalize_concept(heading)
                    if concept:
                        concepts.add(concept)
            
            content_lower = page.content.lower()
            for keyword in self.capability_keywords:
                if keyword in content_lower:
                    concepts.add(keyword)
            
            concept_pages[i] = concepts
        
        return concept_pages

    def _consolidate_capabilities(
        self, 
        concept_pages: Dict[int, Set[str]], 
        pages: List[NormalizedPage]
    ) -> Dict[str, List[int]]:
        """Consolidate concepts into capability groups."""
        concept_freq: Counter = Counter()
        for concepts in concept_pages.values():
            concept_freq.update(concepts)
        
        recurring_concepts = {
            c for c, count in concept_freq.items() 
            if count >= self.min_pages_per_module
        }
        
        capability_groups: Dict[str, List[int]] = defaultdict(list)
        
        for page_idx, concepts in concept_pages.items():
            matching = concepts & recurring_concepts
            if matching:
                primary = max(matching, key=len)
                capability_groups[primary].append(page_idx)
            else:
                page = pages[page_idx]
                inferred = self._infer_capability_from_url(page.url)
                if inferred and not self._is_blacklisted(inferred):
                    capability_groups[inferred].append(page_idx)
        
        return dict(capability_groups)
    
    def _is_blacklisted(self, text: str) -> bool:
        """Check if text matches blacklist patterns."""
        text_lower = text.lower()
        for pattern in self.blacklist_patterns:
            if re.search(pattern, text_lower):
                return True
        return False
    
    def _normalize_concept(self, text: str) -> str:
        """Normalize a concept name."""
        text = re.sub(r'\s*[-\u2013]\s*(documentation|guide|overview|help).*$', '', text, flags=re.I)
        text = re.sub(r'^(introduction to|about|understanding)\s+', '', text, flags=re.I)
        text = re.sub(r'\s+(in|for|with)\s+\w+$', '', text, flags=re.I)
        
        text = text.strip()
        
        if len(text) < 3 or len(text) > 50:
            return ''
        
        if self._is_blacklisted(text):
            return ''
        
        return text.title()
    
    def _infer_capability_from_url(self, url: str) -> str:
        """Infer capability from URL path."""
        path = urlparse(url).path.lower()
        parts = [p for p in path.split('/') if p and len(p) > 2]
        
        for part in parts:
            if part in ('docs', 'help', 'article', 'articles', 'en', 'us', 'support', 'reference'):
                continue
            
            for keyword in self.capability_keywords:
                if keyword in part:
                    return keyword.title() + ' Management'
        
        return ''
    
    def _create_capability_candidate(
        self, 
        capability: str, 
        pages: List[NormalizedPage]
    ) -> Optional[ModuleCandidate]:
        """Create a module candidate for a capability."""
        valid_headings = []
        for page in pages:
            for heading in page.headings:
                if not self._is_blacklisted(heading) and len(heading) > 3:
                    valid_headings.append(heading)
        
        if not valid_headings and not pages:
            return None
        
        return ModuleCandidate(
            name=capability,
            source_pages=[p.url for p in pages],
            extracted_content=[p.content for p in pages],
            headings=list(set(valid_headings))[:15]
        )
    
    def _merge_to_target(self) -> List[ModuleCandidate]:
        """Merge modules to reach target count."""
        sorted_candidates = sorted(
            self.module_candidates,
            key=lambda c: sum(len(content) for content in c.extracted_content),
            reverse=True
        )
        
        top_modules = sorted_candidates[:self.max_modules - 1]
        remaining = sorted_candidates[self.max_modules - 1:]
        
        if remaining:
            merged_pages: List[str] = []
            merged_content: List[str] = []
            merged_headings: List[str] = []
            
            for candidate in remaining:
                merged_pages.extend(candidate.source_pages)
                merged_content.extend(candidate.extracted_content)
                merged_headings.extend(candidate.headings)
            
            merged = ModuleCandidate(
                name='Additional Capabilities',
                source_pages=merged_pages,
                extracted_content=merged_content,
                headings=list(set(merged_headings))[:15]
            )
            top_modules.append(merged)
        
        return top_modules
    
    def get_module_candidates(self) -> List[ModuleCandidate]:
        return self.module_candidates
    
    def is_over_fragmented(self) -> bool:
        return len(self.module_candidates) > self.max_modules
    
    def get_archetype(self) -> Optional[DocArchetype]:
        return self.archetype
    
    def get_archetype_config(self) -> Dict:
        """Get the configuration for the current archetype."""
        if self.archetype:
            return ARCHETYPE_CONFIG.get(self.archetype, ARCHETYPE_CONFIG[DocArchetype.UNKNOWN])
        return ARCHETYPE_CONFIG[DocArchetype.UNKNOWN]
