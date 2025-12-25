"""Archetype detection agent for classifying documentation types."""
import re
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass
from enum import Enum
from core.models import NormalizedPage


# Common verbs and nouns for frequency analysis
# Verbs indicate procedural/how-to content
COMMON_VERBS = {
    'click', 'select', 'choose', 'enter', 'type', 'navigate', 'go', 'open',
    'close', 'create', 'delete', 'update', 'edit', 'add', 'remove', 'install',
    'configure', 'set', 'enable', 'disable', 'run', 'execute', 'start', 'stop',
    'deploy', 'build', 'test', 'check', 'verify', 'confirm', 'submit', 'save',
    'download', 'upload', 'import', 'export', 'copy', 'paste', 'drag', 'drop',
    'scroll', 'expand', 'collapse', 'toggle', 'switch', 'press', 'tap', 'swipe',
}

# Nouns indicate reference/conceptual content
COMMON_NOUNS = {
    'endpoint', 'api', 'parameter', 'field', 'schema', 'resource', 'object',
    'command', 'flag', 'option', 'argument', 'variable', 'setting', 'config',
    'module', 'component', 'service', 'feature', 'capability', 'function',
    'method', 'class', 'interface', 'type', 'property', 'attribute', 'value',
    'request', 'response', 'header', 'body', 'payload', 'token', 'key', 'id',
    'dashboard', 'panel', 'widget', 'view', 'page', 'screen', 'tab', 'menu',
}


class DocArchetype(Enum):
    """Documentation archetypes."""
    SAAS_FEATURE = "saas_feature"
    HOWTO_GUIDE = "howto_guide"
    API_REFERENCE = "api_reference"
    CLI_REFERENCE = "cli_reference"
    CONFIG_SETTINGS = "config_settings"
    KNOWLEDGE_BASE = "knowledge_base"
    UNKNOWN = "unknown"


@dataclass
class ArchetypeResult:
    """Result of archetype classification."""
    primary: DocArchetype
    secondary: List[DocArchetype]
    confidence: float
    signals: Dict[str, int]


class ArchetypeAgent:
    """Classifies documentation into archetypes based on structural patterns."""
    
    # Patterns for each archetype
    SAAS_PATTERNS = {
        'headings': [
            r'\bfeatures?\b', r'\bcapabilit', r'\bmodule\b', r'\bplatform\b',
            r'\bdashboard\b', r'\banalytics\b', r'\breporting\b', r'\bworkflow\b',
            r'\bautomation\b', r'\bintegration\b', r'\bmanagement\b',
        ],
        'content': [
            r'\byour (organization|company|team)\b', r'\busers can\b',
            r'\bsaas\b', r'\bsubscription\b', r'\blicense\b',
        ],
    }
    
    HOWTO_PATTERNS = {
        'headings': [
            r'^how to\b', r'^step\s*\d', r'^\d+\.\s', r'\bguide\b',
            r'\btutorial\b', r'\bwalkthrough\b', r'\blearn how\b',
        ],
        'content': [
            r'\bclick\s+(on\s+)?the\b', r'\bselect\b.*\bfrom\b',
            r'\bnavigate to\b', r'\bfollow these steps\b',
            r'\bfirst,?\s', r'\bnext,?\s', r'\bthen,?\s', r'\bfinally,?\s',
        ],
    }
    
    API_PATTERNS = {
        'headings': [
            r'\bendpoint\b', r'\bapi\b', r'\brequest\b', r'\bresponse\b',
            r'\bget\s+/', r'\bpost\s+/', r'\bput\s+/', r'\bdelete\s+/',
            r'\bparameters?\b', r'\bschema\b',
        ],
        'content': [
            r'\b(GET|POST|PUT|DELETE|PATCH)\s+/', r'\bapplication/json\b',
            r'\bauthorization:\s*bearer\b', r'\bcurl\s+-', r'\b200\s+ok\b',
            r'\brequest body\b', r'\bresponse body\b', r'\bheaders?\b',
        ],
    }
    
    CLI_PATTERNS = {
        'headings': [
            r'\bcommand\b', r'\bcli\b', r'\bterminal\b', r'\bshell\b',
            r'\busage\b', r'\bsynopsis\b', r'\boptions?\b', r'\bflags?\b',
        ],
        'content': [
            r'^\s*\$\s+\w+', r'\b--\w+', r'\b-[a-z]\b',
            r'\brun\s+the\s+(following\s+)?command\b',
            r'\bexecute\b', r'\benv(ironment)?\s+var',
        ],
    }
    
    CONFIG_PATTERNS = {
        'headings': [
            r'\bconfigur', r'\bsettings?\b', r'\bpreferences?\b',
            r'\boptions?\b', r'\bparameters?\b', r'\bproperties\b',
        ],
        'content': [
            r'\bset\s+the\b', r'\bdefault\s+value\b', r'\benable\b.*\bdisable\b',
            r'\b(true|false)\b', r'\byaml\b', r'\bjson\b', r'\btoml\b',
        ],
    }
    
    KB_PATTERNS = {
        'headings': [
            r'\bfaq\b', r'\bfrequently\s+asked\b', r'\bknowledge\s+base\b',
            r'\bhelp\s+center\b', r'\bsupport\b', r'\btroubleshoot',
            r'^\?', r'\bwhy\b', r'\bwhat\s+is\b', r'\bhow\s+do\s+i\b',
        ],
        'content': [
            r'\bquestion\b.*\banswer\b', r'\bq:\s', r'\ba:\s',
            r'\bif you\'re experiencing\b', r'\bcommon\s+(issues?|problems?)\b',
        ],
    }
    
    # Module eligibility blacklists per archetype
    MODULE_BLACKLISTS = {
        DocArchetype.SAAS_FEATURE: [
            r'\bwelcome\b', r'\bonboarding\b', r'\bgetting\s+started\b',
            r'\bui\s+navigation\b', r'\bquick\s+start\b',
        ],
        DocArchetype.HOWTO_GUIDE: [
            r'.*',  # Never emit modules from how-to guides
        ],
        DocArchetype.API_REFERENCE: [
            r'^(get|post|put|delete|patch)\s+/', r'\bendpoint\b',
            r'\bparameter\b', r'\bfield\b', r'\bschema\b',
        ],
        DocArchetype.CLI_REFERENCE: [
            r'^--', r'^-[a-z]$', r'\bflag\b', r'\bcommand\b',
            r'\benv\s+var', r'\benvironment\s+variable\b',
        ],
        DocArchetype.CONFIG_SETTINGS: [
            r'\bsingle\s+setting\b', r'\bflag\b', r'\bparameter\b',
        ],
        DocArchetype.KNOWLEDGE_BASE: [
            r'^q:', r'\bfaq\b', r'\bquestion\b',
        ],
    }
    
    def __init__(self):
        self.classification_log: List[Dict] = []
    
    def classify(self, pages: List[NormalizedPage]) -> ArchetypeResult:
        """Classify documentation pages into an archetype."""
        signals = self._collect_signals(pages)
        scores = self._compute_scores(signals)
        
        # Determine primary archetype
        primary, confidence = self._determine_primary(scores)
        secondary = self._determine_secondary(scores, primary)
        
        result = ArchetypeResult(
            primary=primary,
            secondary=secondary,
            confidence=confidence,
            signals=signals
        )
        
        self._log_classification(result, scores)
        return result
    
    def _collect_signals(self, pages: List[NormalizedPage]) -> Dict[str, int]:
        """Collect pattern signals from all pages."""
        signals = {
            'saas_heading': 0, 'saas_content': 0,
            'howto_heading': 0, 'howto_content': 0,
            'api_heading': 0, 'api_content': 0,
            'cli_heading': 0, 'cli_content': 0,
            'config_heading': 0, 'config_content': 0,
            'kb_heading': 0, 'kb_content': 0,
            'code_blocks': 0, 'tables': 0,
            'total_pages': len(pages),
            # New signals for verb/noun analysis
            'verb_count': 0, 'noun_count': 0,
            # New signals for URL patterns
            'url_api': 0, 'url_cli': 0, 'url_reference': 0,
            'url_guide': 0, 'url_faq': 0,
            # New signals for code block types
            'code_shell': 0, 'code_api_request': 0, 'code_config': 0,
        }
        
        for page in pages:
            # Check headings
            for heading in page.headings:
                h_lower = heading.lower()
                signals['saas_heading'] += self._count_matches(h_lower, self.SAAS_PATTERNS['headings'])
                signals['howto_heading'] += self._count_matches(h_lower, self.HOWTO_PATTERNS['headings'])
                signals['api_heading'] += self._count_matches(h_lower, self.API_PATTERNS['headings'])
                signals['cli_heading'] += self._count_matches(h_lower, self.CLI_PATTERNS['headings'])
                signals['config_heading'] += self._count_matches(h_lower, self.CONFIG_PATTERNS['headings'])
                signals['kb_heading'] += self._count_matches(h_lower, self.KB_PATTERNS['headings'])
            
            # Check content
            c_lower = page.content.lower()
            signals['saas_content'] += self._count_matches(c_lower, self.SAAS_PATTERNS['content'])
            signals['howto_content'] += self._count_matches(c_lower, self.HOWTO_PATTERNS['content'])
            signals['api_content'] += self._count_matches(c_lower, self.API_PATTERNS['content'])
            signals['cli_content'] += self._count_matches(c_lower, self.CLI_PATTERNS['content'])
            signals['config_content'] += self._count_matches(c_lower, self.CONFIG_PATTERNS['content'])
            signals['kb_content'] += self._count_matches(c_lower, self.KB_PATTERNS['content'])
            
            # Count code blocks and tables
            signals['code_blocks'] += len(re.findall(r'```|\bpre\b|<code>', c_lower))
            signals['tables'] += len(re.findall(r'\|.*\||\btable\b', c_lower))
            
            # Analyze verb vs noun frequency (Task 1.1)
            verb_count, noun_count = self._analyze_verb_noun_ratio(page.content)
            signals['verb_count'] += verb_count
            signals['noun_count'] += noun_count
            
            # Analyze URL patterns (Task 1.2)
            url_signals = self._analyze_url_patterns(page.url)
            for key, value in url_signals.items():
                signals[key] += value
            
            # Analyze code block types (Task 1.3)
            code_type_signals = self._analyze_code_block_types(page.content)
            for key, value in code_type_signals.items():
                signals[key] += value
        
        return signals
    
    def _analyze_verb_noun_ratio(self, content: str) -> Tuple[int, int]:
        """
        Analyze verb vs noun frequency in content.
        
        High verb frequency indicates procedural/how-to content.
        High noun frequency indicates reference/conceptual content.
        
        Returns:
            Tuple of (verb_count, noun_count)
        """
        # Tokenize content into words
        words = re.findall(r'\b[a-z]+\b', content.lower())
        
        verb_count = sum(1 for word in words if word in COMMON_VERBS)
        noun_count = sum(1 for word in words if word in COMMON_NOUNS)
        
        return verb_count, noun_count
    
    def _analyze_url_patterns(self, url: str) -> Dict[str, int]:
        """
        Analyze URL structure for archetype signals.
        
        Detects patterns like /api/, /cli/, /reference/, /guide/, /faq/
        that indicate documentation type.
        
        Returns:
            Dictionary of URL pattern signals
        """
        url_lower = url.lower()
        signals = {
            'url_api': 0,
            'url_cli': 0,
            'url_reference': 0,
            'url_guide': 0,
            'url_faq': 0,
        }
        
        # API patterns
        if re.search(r'/api[s]?/', url_lower) or re.search(r'/rest/', url_lower):
            signals['url_api'] = 1
        
        # CLI patterns
        if re.search(r'/cli/', url_lower) or re.search(r'/command[s]?/', url_lower):
            signals['url_cli'] = 1
        
        # Reference patterns
        if re.search(r'/reference/', url_lower) or re.search(r'/ref/', url_lower):
            signals['url_reference'] = 1
        
        # Guide/tutorial patterns
        if re.search(r'/guide[s]?/', url_lower) or re.search(r'/tutorial[s]?/', url_lower) or re.search(r'/how-?to/', url_lower):
            signals['url_guide'] = 1
        
        # FAQ/KB patterns
        if re.search(r'/faq/', url_lower) or re.search(r'/kb/', url_lower) or re.search(r'/knowledge-?base/', url_lower) or re.search(r'/help/', url_lower):
            signals['url_faq'] = 1
        
        return signals
    
    def _analyze_code_block_types(self, content: str) -> Dict[str, int]:
        """
        Analyze code blocks to classify their types.
        
        Detects:
        - Shell commands (bash, sh, shell, $, etc.)
        - API requests (curl, HTTP methods, JSON payloads)
        - Config files (yaml, json, toml, ini, xml)
        
        Returns:
            Dictionary of code block type signals
        """
        signals = {
            'code_shell': 0,
            'code_api_request': 0,
            'code_config': 0,
        }
        
        # Find all code blocks (```...``` or indented blocks)
        code_blocks = re.findall(r'```(\w*)\n(.*?)```', content, re.DOTALL | re.IGNORECASE)
        
        for lang, block_content in code_blocks:
            lang_lower = lang.lower() if lang else ''
            block_lower = block_content.lower()
            
            # Shell command detection
            if lang_lower in ('bash', 'sh', 'shell', 'zsh', 'powershell', 'cmd', 'console', 'terminal'):
                signals['code_shell'] += 1
            elif re.search(r'^\s*\$\s+\w+', block_content, re.MULTILINE):
                signals['code_shell'] += 1
            elif re.search(r'\b(npm|yarn|pip|docker|kubectl|git|aws|gcloud|az)\s+', block_lower):
                signals['code_shell'] += 1
            
            # API request detection
            if re.search(r'\bcurl\s+-', block_lower):
                signals['code_api_request'] += 1
            elif re.search(r'\b(GET|POST|PUT|DELETE|PATCH)\s+/', block_content):
                signals['code_api_request'] += 1
            elif re.search(r'https?://.*api', block_lower):
                signals['code_api_request'] += 1
            elif lang_lower == 'http':
                signals['code_api_request'] += 1
            
            # Config file detection
            if lang_lower in ('yaml', 'yml', 'json', 'toml', 'ini', 'xml', 'conf', 'config'):
                signals['code_config'] += 1
            elif re.search(r'^\s*[\w_]+\s*[:=]\s*', block_content, re.MULTILINE):
                # Key-value patterns common in config files
                if re.search(r'(port|host|database|username|password|timeout|enabled|disabled)', block_lower):
                    signals['code_config'] += 1
        
        return signals
    
    def _count_matches(self, text: str, patterns: List[str]) -> int:
        """Count pattern matches in text."""
        count = 0
        for pattern in patterns:
            count += len(re.findall(pattern, text, re.IGNORECASE))
        return count
    
    def _compute_scores(self, signals: Dict[str, int]) -> Dict[DocArchetype, float]:
        """Compute archetype scores from signals."""
        total_pages = max(signals['total_pages'], 1)
        
        # Calculate verb/noun ratio for weighting
        total_verb_noun = signals.get('verb_count', 0) + signals.get('noun_count', 0)
        verb_ratio = signals.get('verb_count', 0) / max(total_verb_noun, 1)
        noun_ratio = signals.get('noun_count', 0) / max(total_verb_noun, 1)
        
        # URL pattern weights
        url_api_weight = signals.get('url_api', 0) * 2
        url_cli_weight = signals.get('url_cli', 0) * 2
        url_guide_weight = signals.get('url_guide', 0) * 2
        url_faq_weight = signals.get('url_faq', 0) * 2
        url_reference_weight = signals.get('url_reference', 0) * 1.5
        
        # Code block type weights
        code_shell_weight = signals.get('code_shell', 0) * 1.5
        code_api_weight = signals.get('code_api_request', 0) * 1.5
        code_config_weight = signals.get('code_config', 0) * 1.5
        
        scores = {
            DocArchetype.SAAS_FEATURE: (
                (signals['saas_heading'] * 2 + signals['saas_content']) / total_pages
                + noun_ratio * 0.5  # SaaS docs tend to be noun-heavy (features, capabilities)
            ),
            DocArchetype.HOWTO_GUIDE: (
                (signals['howto_heading'] * 3 + signals['howto_content']) / total_pages
                + verb_ratio * 1.0  # How-to guides are verb-heavy (click, select, navigate)
                + url_guide_weight / total_pages
            ),
            DocArchetype.API_REFERENCE: (
                (signals['api_heading'] * 2 + signals['api_content'] + signals['code_blocks'] * 0.5) / total_pages
                + url_api_weight / total_pages
                + url_reference_weight / total_pages
                + code_api_weight / total_pages
                + noun_ratio * 0.3  # API docs are noun-heavy (endpoints, parameters)
            ),
            DocArchetype.CLI_REFERENCE: (
                (signals['cli_heading'] * 2 + signals['cli_content'] + signals['code_blocks'] * 0.5) / total_pages
                + url_cli_weight / total_pages
                + url_reference_weight / total_pages
                + code_shell_weight / total_pages
            ),
            DocArchetype.CONFIG_SETTINGS: (
                (signals['config_heading'] * 2 + signals['config_content']) / total_pages
                + code_config_weight / total_pages
                + noun_ratio * 0.3  # Config docs are noun-heavy (settings, parameters)
            ),
            DocArchetype.KNOWLEDGE_BASE: (
                (signals['kb_heading'] * 2 + signals['kb_content']) / total_pages
                + url_faq_weight / total_pages
            ),
        }
        
        return scores
    
    def _determine_primary(self, scores: Dict[DocArchetype, float]) -> Tuple[DocArchetype, float]:
        """Determine primary archetype from scores."""
        if not scores:
            return DocArchetype.UNKNOWN, 0.0
        
        max_archetype = max(scores, key=scores.get)
        max_score = scores[max_archetype]
        
        # Require minimum confidence
        if max_score < 0.5:
            return DocArchetype.UNKNOWN, max_score
        
        # Normalize confidence to 0-1
        total = sum(scores.values())
        confidence = max_score / total if total > 0 else 0.0
        
        return max_archetype, min(confidence, 1.0)
    
    def _determine_secondary(
        self, 
        scores: Dict[DocArchetype, float], 
        primary: DocArchetype
    ) -> List[DocArchetype]:
        """Determine secondary archetypes."""
        secondary = []
        threshold = 0.3
        
        for archetype, score in scores.items():
            if archetype != primary and score >= threshold:
                secondary.append(archetype)
        
        return sorted(secondary, key=lambda a: scores[a], reverse=True)[:2]
    
    def _log_classification(self, result: ArchetypeResult, scores: Dict[DocArchetype, float]):
        """Log classification for debugging."""
        self.classification_log.append({
            'primary': result.primary.value,
            'confidence': result.confidence,
            'scores': {k.value: v for k, v in scores.items()},
            'signals': result.signals,
        })
    
    def is_module_eligible(self, name: str, archetype: DocArchetype) -> bool:
        """Check if a module name is eligible for the given archetype."""
        blacklist = self.MODULE_BLACKLISTS.get(archetype, [])
        name_lower = name.lower()
        
        for pattern in blacklist:
            if re.search(pattern, name_lower):
                return False
        
        return True
    
    def get_abstraction_level(self, archetype: DocArchetype) -> str:
        """Get the expected abstraction level for module descriptions."""
        levels = {
            DocArchetype.SAAS_FEATURE: "capability",
            DocArchetype.HOWTO_GUIDE: "task",
            DocArchetype.API_REFERENCE: "domain",
            DocArchetype.CLI_REFERENCE: "concept",
            DocArchetype.CONFIG_SETTINGS: "feature_area",
            DocArchetype.KNOWLEDGE_BASE: "theme",
        }
        return levels.get(archetype, "general")
    
    def get_classification_log(self) -> List[Dict]:
        return self.classification_log
