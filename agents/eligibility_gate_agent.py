"""
Global Module Eligibility Gate Agent.

This agent implements a mandatory, final filtering step that runs AFTER:
- archetype_detection
- hierarchy_inference
- consolidation / deduplication

and BEFORE output emission.

A module is eligible ONLY if:
1. It represents a capability or functional area, not a reference artifact
2. Its name does NOT contain CLI flags, command names, parentheses with options, or meta terms
3. Its description is a coherent, grounded sentence at capability level
4. It aggregates or abstracts over multiple related features OR is explicitly described as a capability

For CLI/Reference archetypes: Reference artifacts are NEVER eligible as modules.
For SaaS/Feature archetypes: Only stable capability areas survive.

Drop Policy: If a module fails eligibility, drop it silently. Zero modules is a valid outcome.
"""
import re
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass
from enum import Enum

from core.models import Module
from agents.archetype_agent import DocArchetype


@dataclass
class EligibilityResult:
    """Result of eligibility gate filtering."""
    eligible_modules: List[Module]
    dropped_modules: List[Tuple[str, str]]  # (module_name, drop_reason)
    total_input: int
    total_output: int


class EligibilityGateAgent:
    """
    Global, archetype-aware module eligibility filter.
    
    This is the FINAL gate before output emission. No module may appear
    in the final output unless it passes ALL eligibility criteria.
    
    Hard Rules:
    - Reference artifacts are NEVER eligible as modules
    - Invalid modules are dropped, not rewritten
    - Zero modules is a valid outcome
    """
    
    # CLI flag patterns - modules containing these are reference artifacts
    CLI_FLAG_PATTERNS = [
        r'--[a-zA-Z][\w-]*',           # Long flags: --flag, --some-flag
        r'\s-[a-zA-Z]\b',               # Short flags: -x, -v
        r'^-[a-zA-Z]$',                 # Single short flag as name
        r'\[-[a-zA-Z]\]',               # Optional short flag: [-x]
        r'\[--[a-zA-Z][\w-]*\]',        # Optional long flag: [--flag]
    ]
    
    # Command name patterns - single commands are reference artifacts
    COMMAND_PATTERNS = [
        r'^(docker|kubectl|npm|yarn|pip|git|aws|gcloud|az|terraform|ansible|helm)\s+\w+$',  # CLI tool commands
        r'^[a-z]+\s+(run|exec|start|stop|build|push|pull|create|delete|get|set|list|show|describe)$',  # verb commands
    ]
    
    # Parentheses with options patterns - reference syntax
    PARENTHESES_OPTION_PATTERNS = [
        r'\([^)]*\|[^)]*\)',            # (option1|option2)
        r'\[[^\]]*\|[^\]]*\]',          # [option1|option2]
        r'<[^>]+>',                      # <placeholder>
        r'\{[^}]*\|[^}]*\}',            # {option1|option2}
    ]
    
    # Meta terms that indicate reference artifacts, not capabilities
    META_TERM_PATTERNS = [
        r'\bknown\s+limitations?\b',
        r'\blimitations?\b',
        r'\busage\b',
        r'\bsyntax\b',
        r'\bsynopsis\b',
        r'\bexamples?\b',
        r'\bquick\s+start\b',
        r'\bgetting\s+started\b',
        r'\binstallation\b',
        r'\bprerequisites?\b',
        r'\brequirements?\b',
        r'\bcompatibility\b',
        r'\brelease\s+notes?\b',
        r'\bchangelog\b',
        r'\bversion\s+history\b',
        r'\bdeprecated?\b',
        r'\blegacy\b',
        r'\bmigration\b',
        r'\bupgrade\b',
        r'\btroubleshooting\b',
        r'\bfaq\b',
        r'\bglossary\b',
        r'\breference\b',
        r'\bappendix\b',
        r'\bindex\b',
    ]
    
    # Description patterns that indicate reference-level content, not capability-level
    REFERENCE_DESCRIPTION_PATTERNS = [
        r'\bflag\b',
        r'\bcommand\b',
        r'\boption\b',
        r'\bargument\b',
        r'\bparameter\b',
        r'\bsyntax\b',
        r'\busage\b',
        r'\bexample\b',
        r'^\s*\$\s+',                    # Shell prompt
        r'\b(GET|POST|PUT|DELETE|PATCH)\s+/',  # HTTP methods
        r'/v\d+/',                        # API versioning
        r'\bendpoint\b',
        r'\benv\s+var',
        r'\benvironment\s+variable\b',
    ]
    
    # Patterns indicating single-item reference pages
    SINGLE_ITEM_PATTERNS = [
        r'^the\s+\w+\s+(flag|option|command|parameter)\b',
        r'^this\s+(flag|option|command|parameter)\b',
        r'^use\s+the\s+\w+\s+(flag|option)\b',
        r'^sets?\s+the\b',
        r'^specifies?\s+the\b',
        r'^defines?\s+the\b',
        r'^enables?\s+the\b',
        r'^disables?\s+the\b',
    ]
    
    # Archetype-specific strict rules
    ARCHETYPE_RULES = {
        DocArchetype.CLI_REFERENCE: {
            'reference_never_eligible': True,
            'require_abstraction': True,
            'min_aggregation': 3,  # Must aggregate 3+ related features
        },
        DocArchetype.API_REFERENCE: {
            'reference_never_eligible': True,
            'require_abstraction': True,
            'min_aggregation': 2,
        },
        DocArchetype.CONFIG_SETTINGS: {
            'reference_never_eligible': True,
            'require_abstraction': True,
            'min_aggregation': 2,
        },
        DocArchetype.SAAS_FEATURE: {
            'reference_never_eligible': False,
            'require_abstraction': True,
            'min_aggregation': 1,
        },
        DocArchetype.KNOWLEDGE_BASE: {
            'reference_never_eligible': True,
            'require_abstraction': True,
            'min_aggregation': 2,
        },
        DocArchetype.HOWTO_GUIDE: {
            'reference_never_eligible': True,
            'require_abstraction': True,
            'min_aggregation': 0,  # How-to guides shouldn't emit modules anyway
        },
        DocArchetype.UNKNOWN: {
            'reference_never_eligible': False,
            'require_abstraction': True,
            'min_aggregation': 1,
        },
    }
    
    def __init__(self):
        self.archetype: Optional[DocArchetype] = None
        self.dropped_modules: List[Tuple[str, str]] = []
        self._rules: Dict = {}
    
    def set_archetype(self, archetype: DocArchetype) -> None:
        """Configure the gate based on detected archetype."""
        self.archetype = archetype
        self._rules = self.ARCHETYPE_RULES.get(
            archetype, 
            self.ARCHETYPE_RULES[DocArchetype.UNKNOWN]
        )
    
    def filter(self, modules: List[Module]) -> EligibilityResult:
        """
        Apply the global eligibility gate to filter modules.
        
        This is the FINAL, MANDATORY gate. All modules must pass ALL criteria.
        
        Args:
            modules: List of modules to filter
            
        Returns:
            EligibilityResult with eligible modules and drop information
        """
        self.dropped_modules = []
        eligible: List[Module] = []
        
        for module in modules:
            is_eligible, reason = self._check_eligibility(module)
            
            if is_eligible:
                eligible.append(module)
            else:
                self.dropped_modules.append((module.module, reason))
                print(f"[ELIGIBILITY GATE] Dropped '{module.module}': {reason}")
        
        return EligibilityResult(
            eligible_modules=eligible,
            dropped_modules=self.dropped_modules,
            total_input=len(modules),
            total_output=len(eligible)
        )
    
    def _check_eligibility(self, module: Module) -> Tuple[bool, str]:
        """
        Check if a module passes ALL eligibility criteria.
        
        Returns:
            Tuple of (is_eligible, reason_if_not)
        """
        name = module.module
        description = module.Description
        
        # Criterion 1: Name must not contain CLI flags
        if self._contains_cli_flags(name):
            return False, "Name contains CLI flags"
        
        # Criterion 2: Name must not be a command name
        if self._is_command_name(name):
            return False, "Name is a command reference"
        
        # Criterion 3: Name must not contain parentheses with options
        if self._contains_option_syntax(name):
            return False, "Name contains option syntax"
        
        # Criterion 4: Name must not contain meta terms
        if self._contains_meta_terms(name):
            return False, "Name contains meta terms (reference artifact)"
        
        # Criterion 5: Description must be coherent capability-level
        if not self._is_capability_description(description):
            return False, "Description is not capability-level"
        
        # Criterion 6: Description must not be reference-level
        if self._is_reference_description(description):
            return False, "Description is reference-level content"
        
        # Criterion 7: Description must not describe a single item
        if self._describes_single_item(description):
            return False, "Description scoped to single flag/command/parameter"
        
        # Criterion 8: Archetype-specific rules
        archetype_check, archetype_reason = self._check_archetype_rules(module)
        if not archetype_check:
            return False, archetype_reason
        
        return True, ""
    
    def _contains_cli_flags(self, name: str) -> bool:
        """Check if name contains CLI flag patterns."""
        for pattern in self.CLI_FLAG_PATTERNS:
            if re.search(pattern, name, re.IGNORECASE):
                return True
        return False
    
    def _is_command_name(self, name: str) -> bool:
        """Check if name is a command reference."""
        name_lower = name.lower().strip()
        
        for pattern in self.COMMAND_PATTERNS:
            if re.match(pattern, name_lower):
                return True
        
        # Check for single-word commands that are common CLI tools
        cli_tools = {
            'docker', 'kubectl', 'npm', 'yarn', 'pip', 'git', 'aws', 
            'gcloud', 'az', 'terraform', 'ansible', 'helm', 'make',
            'curl', 'wget', 'ssh', 'scp', 'rsync', 'grep', 'sed', 'awk',
        }
        if name_lower in cli_tools:
            return True
        
        return False
    
    def _contains_option_syntax(self, name: str) -> bool:
        """Check if name contains option/placeholder syntax."""
        for pattern in self.PARENTHESES_OPTION_PATTERNS:
            if re.search(pattern, name):
                return True
        return False
    
    def _contains_meta_terms(self, name: str) -> bool:
        """Check if name contains meta terms indicating reference artifacts."""
        name_lower = name.lower()
        for pattern in self.META_TERM_PATTERNS:
            if re.search(pattern, name_lower):
                return True
        return False
    
    def _is_capability_description(self, description: str) -> bool:
        """
        Check if description is a coherent, capability-level sentence.
        
        A capability-level description:
        - Is a complete sentence (ends with period)
        - Has reasonable length (20-300 chars)
        - Describes behavior at a capability level, not a single item
        - Contains a verb indicating capability (provides, manages, enables, etc.)
        """
        if not description:
            return False
        
        desc = description.strip()
        
        # Must end with proper punctuation
        if not desc.endswith(('.', '!', '?')):
            return False
        
        # Length check
        if len(desc) < 20 or len(desc) > 300:
            return False
        
        # Word count check
        words = desc.split()
        if len(words) < 5:
            return False
        
        # Must contain capability-indicating verbs
        capability_verbs = {
            'provides', 'provide', 'manages', 'manage', 'enables', 'enable',
            'supports', 'support', 'handles', 'handle', 'controls', 'control',
            'automates', 'automate', 'processes', 'process', 'tracks', 'track',
            'monitors', 'monitor', 'organizes', 'organize', 'coordinates', 'coordinate',
            'facilitates', 'facilitate', 'streamlines', 'streamline',
            'centralizes', 'centralize', 'consolidates', 'consolidate',
            'aggregates', 'aggregate', 'integrates', 'integrate',
            'orchestrates', 'orchestrate', 'governs', 'govern',
            'administers', 'administer', 'oversees', 'oversee',
            'is', 'are', 'allows', 'allow', 'helps', 'help',
            'offers', 'offer', 'includes', 'include', 'contains', 'contain',
            'exposes', 'expose', 'delivers', 'deliver', 'performs', 'perform',
        }
        
        desc_lower = desc.lower()
        has_capability_verb = any(
            re.search(r'\b' + verb + r'\b', desc_lower) 
            for verb in capability_verbs
        )
        
        if not has_capability_verb:
            return False
        
        return True
    
    def _is_reference_description(self, description: str) -> bool:
        """Check if description is reference-level content."""
        desc_lower = description.lower()
        
        for pattern in self.REFERENCE_DESCRIPTION_PATTERNS:
            if re.search(pattern, desc_lower):
                return True
        
        return False
    
    def _describes_single_item(self, description: str) -> bool:
        """Check if description is scoped to a single flag/command/parameter."""
        desc_lower = description.lower()
        
        for pattern in self.SINGLE_ITEM_PATTERNS:
            if re.search(pattern, desc_lower):
                return True
        
        return False
    
    def _check_archetype_rules(self, module: Module) -> Tuple[bool, str]:
        """Apply archetype-specific eligibility rules."""
        if not self._rules:
            return True, ""
        
        # For reference archetypes, check if this looks like a reference artifact
        if self._rules.get('reference_never_eligible', False):
            if self._looks_like_reference_artifact(module):
                return False, f"Reference artifact not eligible for {self.archetype.value if self.archetype else 'unknown'} archetype"
        
        # Check abstraction requirement
        if self._rules.get('require_abstraction', False):
            if not self._has_sufficient_abstraction(module):
                return False, "Insufficient abstraction level"
        
        return True, ""
    
    def _looks_like_reference_artifact(self, module: Module) -> bool:
        """
        Determine if a module looks like a reference artifact rather than a capability.
        
        Reference artifacts include:
        - Single command documentation
        - Single flag documentation
        - Single endpoint documentation
        - Single setting documentation
        """
        name_lower = module.module.lower()
        desc_lower = module.Description.lower()
        
        # Check for reference indicators in name
        reference_name_indicators = [
            r'^[a-z]+$',  # Single word (likely a command)
            r'^[a-z]+-[a-z]+$',  # Hyphenated single concept
            r'^\w+\s+(command|flag|option|endpoint|setting|parameter)$',
        ]
        
        for pattern in reference_name_indicators:
            if re.match(pattern, name_lower) and len(name_lower) < 20:
                # Short single-word or hyphenated names are suspicious
                # But allow if description clearly indicates capability
                if not self._description_indicates_capability(desc_lower):
                    return True
        
        # Check for reference indicators in description
        reference_desc_indicators = [
            r'^the\s+\w+\s+(command|flag|option)\b',
            r'^this\s+(command|flag|option)\b',
            r'^(run|execute|use)\s+this\b',
            r'^specifies?\s+(the|a)\b',
            r'^sets?\s+(the|a)\b',
        ]
        
        for pattern in reference_desc_indicators:
            if re.match(pattern, desc_lower):
                return True
        
        return False
    
    def _description_indicates_capability(self, desc_lower: str) -> bool:
        """Check if description clearly indicates a capability area."""
        capability_indicators = [
            r'\bmanagement\b',
            r'\bautomation\b',
            r'\bworkflow\b',
            r'\bintegration\b',
            r'\banalytics\b',
            r'\breporting\b',
            r'\bmonitoring\b',
            r'\bgovernance\b',
            r'\bcompliance\b',
            r'\bsecurity\b',
            r'\borchestration\b',
            r'\bprovisioning\b',
            r'\bcentralize[sd]?\b',
            r'\bconsolidate[sd]?\b',
            r'\baggregate[sd]?\b',
        ]
        
        for pattern in capability_indicators:
            if re.search(pattern, desc_lower):
                return True
        
        return False
    
    def _has_sufficient_abstraction(self, module: Module) -> bool:
        """
        Check if module has sufficient abstraction level.
        
        A module has sufficient abstraction if:
        - It aggregates multiple related features (has submodules)
        - OR its description indicates it covers a broad capability area
        """
        # Check submodule count as proxy for aggregation
        min_aggregation = self._rules.get('min_aggregation', 1)
        
        if len(module.Submodules) >= min_aggregation:
            return True
        
        # Check if description indicates broad capability
        desc_lower = module.Description.lower()
        
        broad_indicators = [
            r'\bmultiple\b',
            r'\bvarious\b',
            r'\brange\s+of\b',
            r'\bsuite\s+of\b',
            r'\bset\s+of\b',
            r'\bcollection\s+of\b',
            r'\bcomprehensive\b',
            r'\bcentralize[sd]?\b',
            r'\bconsolidate[sd]?\b',
            r'\bunified\b',
            r'\bintegrated\b',
            r'\bend-to-end\b',
            r'\bfull\b.*\blifecycle\b',
        ]
        
        for pattern in broad_indicators:
            if re.search(pattern, desc_lower):
                return True
        
        # For SaaS archetypes, be more lenient
        if self.archetype == DocArchetype.SAAS_FEATURE:
            return True
        
        return False
    
    def get_dropped_modules(self) -> List[Tuple[str, str]]:
        """Get list of dropped modules with reasons."""
        return self.dropped_modules
    
    def get_drop_summary(self) -> str:
        """Get a summary of dropped modules."""
        if not self.dropped_modules:
            return "No modules dropped by eligibility gate."
        
        summary_lines = [f"Eligibility gate dropped {len(self.dropped_modules)} module(s):"]
        for name, reason in self.dropped_modules[:10]:  # Show first 10
            summary_lines.append(f"  - '{name}': {reason}")
        
        if len(self.dropped_modules) > 10:
            summary_lines.append(f"  ... and {len(self.dropped_modules) - 10} more")
        
        return "\n".join(summary_lines)
