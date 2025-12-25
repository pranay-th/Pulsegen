"""Description agent for generating strictly grounded module descriptions."""
import re
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING
from core.models import ModuleCandidate, Module
from core.utils import is_grounded

if TYPE_CHECKING:
    from agents.archetype_agent import DocArchetype


class DescriptionAgent:
    """Generates strictly grounded descriptions. No fallbacks or templates."""
    
    # Abstraction levels by archetype - defines what kind of description to generate
    ABSTRACTION_LEVELS = {
        'saas_feature': 'capability',      # What the product does
        'api_reference': 'domain',          # What resources/operations are available
        'cli_reference': 'concept',         # What tasks can be accomplished
        'config_settings': 'feature_area',  # What can be configured
        'knowledge_base': 'theme',          # What topics are covered
        'howto_guide': 'task',              # What tasks are described
        'unknown': 'general',               # General description
    }
    
    # Abstraction-specific descriptive verbs
    ABSTRACTION_VERBS = {
        'capability': ['provides', 'manages', 'enables', 'supports', 'handles', 'controls', 'automates'],
        'domain': ['exposes', 'provides', 'manages', 'handles', 'supports', 'contains'],
        'concept': ['performs', 'executes', 'handles', 'manages', 'supports', 'enables'],
        'feature_area': ['configures', 'controls', 'manages', 'defines', 'specifies', 'sets'],
        'theme': ['covers', 'addresses', 'explains', 'describes', 'discusses', 'answers'],
        'task': ['guides', 'shows', 'demonstrates', 'explains', 'walks through'],
        'general': ['provides', 'manages', 'handles', 'supports', 'contains'],
    }
    
    # Patterns that indicate incoherent descriptions for specific archetypes
    INCOHERENT_PATTERNS = {
        'capability': [
            r'\bstep\s+\d', r'\bclick\b', r'\bnavigate\b',  # Procedural content
            r'\b(GET|POST|PUT|DELETE)\s+/', r'\bendpoint\b',  # API content
            r'\b--\w+', r'\bflag\b', r'\bcommand\b',  # CLI content
        ],
        'domain': [
            r'\bstep\s+\d', r'\bclick\b', r'\bnavigate\b',  # Procedural content
            r'\bdashboard\b', r'\bworkflow\b',  # SaaS content
        ],
        'concept': [
            r'\bstep\s+\d', r'\bclick\b', r'\bnavigate\b',  # Procedural content
            r'\b(GET|POST|PUT|DELETE)\s+/',  # API content
        ],
        'feature_area': [
            r'\bstep\s+\d', r'\bclick\b',  # Procedural content
        ],
        'theme': [
            r'\b(GET|POST|PUT|DELETE)\s+/',  # API content
            r'\b--\w+', r'\bcommand\b',  # CLI content
        ],
        'task': [],  # Tasks are procedural by nature
        'general': [],
    }
    
    # Patterns indicating raw/invalid content
    INVALID_PATTERNS = [
        r'^\d+\.\s',  # Step numbers
        r'^step\s+\d',  # "Step 1"
        r'click\s+(here|the|on)',  # UI instructions
        r'^\s*[-•]\s',  # Bullet points
        r'\n',  # Any newlines
        r'^\s*\|',  # Table rows
        r'\btab\b|\bscreen\b|\bbutton\b|\bpage\b|\bdashboard\b',  # UI references
        r'\bsidebar\b|\bnavigation\b|\bmenu\b|\bdropdown\b',
        r'screenshot|image|figure\s+\d',
        r'see\s+(below|above|the)',
        r'as\s+shown\s+(in|below)',
        r'^\s*note:',
        r'^\s*tip:',
    ]
    
    # Verbs to avoid unless directly quoted
    AVOID_VERBS = [
        'helps', 'enables', 'allows', 'streamlines', 'empowers',
        'facilitates', 'simplifies', 'enhances', 'improves',
    ]
    
    # Blacklist for submodule names
    SUBMODULE_BLACKLIST = [
        'overview', 'introduction', 'getting started', 'prerequisites',
        'next steps', 'related articles', 'see also', 'note', 'tip',
        'warning', 'important', 'example', 'summary', 'conclusion',
        'welcome', 'home', 'index', 'contents', 'table of contents',
    ]
    
    def __init__(self):
        self.modules: List[Module] = []
        self.grounding_failures: List[str] = []
        self.drop_reasons: Dict[str, str] = {}
        self._archetype: Optional[str] = None
        self._abstraction_level: str = 'general'
    
    def set_archetype(self, archetype: 'DocArchetype') -> None:
        """
        Set the archetype context for description generation.
        
        This method stores the archetype and determines the appropriate
        abstraction level for generating descriptions.
        
        Args:
            archetype: The DocArchetype enum value for the documentation type
        """
        # Store archetype value (handle both enum and string)
        if hasattr(archetype, 'value'):
            self._archetype = archetype.value
        else:
            self._archetype = str(archetype)
        
        # Determine abstraction level from archetype
        self._abstraction_level = self.ABSTRACTION_LEVELS.get(
            self._archetype, 'general'
        )
    
    def get_archetype(self) -> Optional[str]:
        """Get the current archetype context."""
        return self._archetype
    
    def get_abstraction_level(self) -> str:
        """Get the current abstraction level for descriptions."""
        return self._abstraction_level
    
    def generate_descriptions(self, candidates: List[ModuleCandidate]) -> List[Module]:
        """Generate strictly grounded descriptions. Drop modules that fail."""
        for candidate in candidates:
            module = self._generate_module_description(candidate)
            if module:
                self.modules.append(module)
        return self.modules
    
    def _generate_module_description(self, candidate: ModuleCandidate) -> Module | None:
        description = self._synthesize_strict_description(candidate)
        
        if not description:
            self.grounding_failures.append(candidate.name)
            self.drop_reasons[candidate.name] = "No valid grounded description found"
            return None
        
        # Final validation of description
        if not self._validate_description(description):
            self.grounding_failures.append(candidate.name)
            self.drop_reasons[candidate.name] = "Description failed validation"
            return None
        
        # Validate description coherence for archetype (Requirement 10.3)
        if not self._validate_coherence_for_archetype(description):
            self.grounding_failures.append(candidate.name)
            self.drop_reasons[candidate.name] = f"Description not coherent for archetype '{self._archetype}' at abstraction level '{self._abstraction_level}'"
            return None
        
        submodules = self._extract_valid_submodules(candidate)
        
        return Module(
            module=candidate.name,
            Description=description,
            Submodules=submodules
        )
    
    def _synthesize_strict_description(self, candidate: ModuleCandidate) -> str:
        """Synthesize description strictly from grounded content. No fallbacks."""
        if not candidate.extracted_content:
            return ''
        
        # Collect valid factual sentences
        valid_sentences = []
        for content in candidate.extracted_content:
            sentences = self._extract_factual_sentences(content)
            valid_sentences.extend(sentences)
        
        if not valid_sentences:
            return ''
        
        # Select best sentence that describes what the capability does
        best = self._select_descriptive_sentence(valid_sentences, candidate.name)
        
        if best and is_grounded(best, candidate.extracted_content):
            return best
        
        # No fallback - return empty if no valid description
        return ''
    
    def _extract_factual_sentences(self, content: str) -> List[str]:
        """Extract factual sentences that describe capabilities."""
        # Normalize content - replace multiple newlines with single space
        content = re.sub(r'\n+', ' ', content)
        content = re.sub(r'\s+', ' ', content)
        
        # Remove common prefixes like "Cost Optimization :" 
        content = re.sub(r'^[A-Za-z\s]+\s*:\s*', '', content)
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', content)
        valid = []
        
        for sent in sentences:
            sent = sent.strip()
            # Clean up sentence - remove leading labels
            sent = re.sub(r'^[A-Za-z\s]{1,30}\s*:\s*', '', sent)
            if self._is_factual_sentence(sent):
                valid.append(sent)
        
        return valid
    
    def _is_factual_sentence(self, sentence: str) -> bool:
        """Check if sentence is factual and describes a capability."""
        # Length checks
        if len(sentence) < 40 or len(sentence) > 250:
            return False
        
        # Must end with period
        if not sentence.rstrip().endswith('.'):
            return False
        
        # Must start with capital letter
        if not sentence[0].isupper():
            return False
        
        # Check for invalid patterns
        sent_lower = sentence.lower()
        for pattern in self.INVALID_PATTERNS:
            if re.search(pattern, sent_lower):
                return False
        
        # Word count check
        words = sentence.split()
        if len(words) < 6 or len(words) > 40:
            return False
        
        # Must contain a verb (basic check for action)
        verb_indicators = ['is', 'are', 'was', 'were', 'has', 'have', 'does', 'do',
                          'provides', 'manages', 'tracks', 'monitors', 'controls',
                          'automates', 'processes', 'handles', 'supports', 'includes',
                          'contains', 'displays', 'shows', 'creates', 'generates']
        has_verb = any(v in sent_lower.split() for v in verb_indicators)
        if not has_verb:
            return False
        
        return True
    
    def _select_descriptive_sentence(self, sentences: List[str], module_name: str) -> str:
        """Select the best sentence that describes what the capability does."""
        if not sentences:
            return ''
        
        name_words = set(module_name.lower().split())
        scored: List[Tuple[int, str]] = []
        
        for sent in sentences:
            score = self._score_sentence(sent, name_words)
            if score > 0:
                scored.append((score, sent))
        
        if not scored:
            return ''
        
        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]
    
    def _score_sentence(self, sentence: str, name_words: set) -> int:
        """Score a sentence for suitability as description based on abstraction level."""
        score = 0
        sent_lower = sentence.lower()
        sent_words = set(sent_lower.split())
        
        # Bonus for mentioning module concept
        overlap = len(name_words & sent_words)
        score += overlap * 15
        
        # Get abstraction-specific verbs (Requirement 10.2)
        abstraction_verbs = self.ABSTRACTION_VERBS.get(
            self._abstraction_level, 
            self.ABSTRACTION_VERBS['general']
        )
        
        # Bonus for abstraction-appropriate verbs
        for verb in abstraction_verbs:
            if verb in sent_words:
                score += 12  # Higher bonus for abstraction-aligned verbs
        
        # Bonus for general descriptive verbs (lower weight)
        general_descriptive_verbs = ['provides', 'manages', 'tracks', 'monitors', 'automates',
                            'processes', 'handles', 'supports', 'controls', 'organizes']
        for verb in general_descriptive_verbs:
            if verb in sent_words and verb not in abstraction_verbs:
                score += 5
        
        # Penalty for avoided verbs (unless well-grounded)
        for verb in self.AVOID_VERBS:
            if verb in sent_lower:
                score -= 5
        
        # Penalty for questions
        if '?' in sentence:
            score -= 20
        
        # Bonus for reasonable length
        word_count = len(sentence.split())
        if 10 <= word_count <= 25:
            score += 5
        
        return score
    
    def _validate_description(self, description: str) -> bool:
        """Final validation of description quality."""
        if not description:
            return False
        
        # Must be complete sentence ending with period
        if not description.strip().endswith('.'):
            return False
        
        # Must have subject and action (basic grammar check)
        words = description.split()
        if len(words) < 6:
            return False
        
        # No newlines allowed
        if '\n' in description:
            return False
        
        # No UI references
        ui_terms = ['tab', 'screen', 'button', 'page', 'dashboard', 'sidebar', 
                   'menu', 'dropdown', 'click', 'navigate']
        desc_lower = description.lower()
        for term in ui_terms:
            if re.search(r'\b' + term + r'\b', desc_lower):
                return False
        
        return True
    
    def _extract_valid_submodules(self, candidate: ModuleCandidate) -> Dict[str, str]:
        """Extract valid submodules with grounded descriptions."""
        submodules: Dict[str, str] = {}
        
        for heading in candidate.headings[:10]:
            # Skip if same as module name
            if heading.lower() == candidate.name.lower():
                continue
            
            # Skip blacklisted headings
            if any(bl in heading.lower() for bl in self.SUBMODULE_BLACKLIST):
                continue
            
            # Skip if contains invalid patterns
            if self._has_invalid_pattern(heading):
                continue
            
            # Find valid description
            description = self._find_submodule_description(heading, candidate.extracted_content)
            
            if description and self._validate_description(description):
                submodules[heading] = description
        
        return submodules
    
    def _has_invalid_pattern(self, text: str) -> bool:
        """Check if text has invalid patterns."""
        text_lower = text.lower()
        for pattern in self.INVALID_PATTERNS:
            if re.search(pattern, text_lower):
                return True
        return False
    
    def _find_submodule_description(self, name: str, content_list: List[str]) -> str:
        """Find a grounded description for a submodule."""
        combined = ' '.join(content_list)
        combined = re.sub(r'\n+', ' ', combined)
        
        # Look for content mentioning the submodule
        pattern = re.escape(name) + r'[:\s]+([^.]+\.)'
        match = re.search(pattern, combined, re.IGNORECASE)
        
        if match:
            sentence = match.group(1).strip()
            if self._is_factual_sentence(name + ' ' + sentence):
                return sentence
        
        return ''
    
    def get_modules(self) -> List[Module]:
        return self.modules
    
    def get_grounding_failures(self) -> List[str]:
        return self.grounding_failures
    
    def get_drop_reasons(self) -> Dict[str, str]:
        return self.drop_reasons
    
    def all_grounded(self) -> bool:
        return len(self.grounding_failures) == 0
    
    def _validate_coherence_for_archetype(self, description: str) -> bool:
        """
        Validate that a description is coherent for the current archetype.
        
        This method checks that the description matches the expected abstraction
        level and doesn't contain patterns that indicate content from a different
        archetype (Requirement 10.3).
        
        Args:
            description: The description text to validate
            
        Returns:
            True if the description is coherent for the archetype, False otherwise
        """
        # If no archetype is set, allow all descriptions
        if not self._archetype:
            return True
        
        desc_lower = description.lower()
        
        # Check for incoherent patterns based on abstraction level
        incoherent_patterns = self.INCOHERENT_PATTERNS.get(
            self._abstraction_level, []
        )
        
        for pattern in incoherent_patterns:
            if re.search(pattern, desc_lower):
                return False
        
        # Additional coherence checks based on abstraction level
        abstraction_verbs = self.ABSTRACTION_VERBS.get(
            self._abstraction_level,
            self.ABSTRACTION_VERBS['general']
        )
        
        # For strict archetypes, require at least one abstraction-appropriate verb
        # or a general descriptive structure
        if self._abstraction_level in ('capability', 'domain', 'concept'):
            has_appropriate_verb = any(
                verb in desc_lower.split() for verb in abstraction_verbs
            )
            # Also accept general descriptive verbs
            general_verbs = ['is', 'are', 'provides', 'manages', 'handles', 
                           'supports', 'contains', 'includes']
            has_general_verb = any(
                verb in desc_lower.split() for verb in general_verbs
            )
            
            if not (has_appropriate_verb or has_general_verb):
                # Allow if it's a well-formed declarative sentence
                # (starts with subject, has reasonable structure)
                words = description.split()
                if len(words) < 6:
                    return False
        
        return True
