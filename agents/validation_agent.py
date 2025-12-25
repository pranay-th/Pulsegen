"""Validation agent for strict quality gating."""
import re
import json
from typing import List, Dict, Tuple
from core.models import Module, ExtractionResult
from core.utils import is_grounded


class ValidationAgent:
    """Strict gatekeeper ensuring output quality. Rejects invalid modules."""
    
    PLACEHOLDERS = [
        'TODO', 'FIXME', 'placeholder', 'lorem ipsum', 'TBD', 
        'to be determined', 'insert here', 'coming soon'
    ]
    
    # Patterns indicating raw/invalid content
    INVALID_DESCRIPTION_PATTERNS = [
        r'^\d+\.\s',  # Starts with step number
        r'^step\s+\d',  # "Step 1..."
        r'click\s+(here|the|on)',  # UI instructions
        r'^\s*[-•]\s',  # Bullet points
        r'\n',  # Contains newlines
        r'^\s*\|',  # Table content
        r'screenshot|image below',
        r'see\s+(below|above)',
        r'^note:|^tip:|^warning:',
    ]
    
    # Module name blacklist
    MODULE_NAME_BLACKLIST = [
        'welcome', 'help center', 'overview screen', 'how to',
        'setting', 'step', 'chart type', 'redirect', 'configure',
        'setup', 'install', 'faq', 'glossary', 'release note',
        'changelog', 'what\'s new', 'getting started', 'quick start',
        'troubleshoot', 'contact', 'support', 'pricing', 'terms',
        'privacy', 'legal', 'about us', 'home', 'index',
        'sign up', 'sign in', 'login', 'logout', 'invite code',
        'relationship between', 'datasets and widgets',
        'where to find', 'permission required', 'how do i',
        'accounting and finance', 'tools',
        'choosing', 'right chart', 'flat vs', 'expanded', 'structures',
        'using a', 'to create', 'to add', 'to remove',
        'customize', 'modify', 'live & consistent', 'rule conditions',
        'actions, name', 'source priority',
        'define the', 'know the', 'purpose & audience',
        'issue', 'error', 'unexpected', 'backend',
    ]
    
    def __init__(self):
        self.validation_errors: List[str] = []
        self.grounding_score: float = 1.0
        self.schema_valid: bool = True
    
    def validate(
        self, 
        modules: List[Module],
        source_content: Dict[str, List[str]] | None = None
    ) -> Tuple[bool, ExtractionResult]:
        """Validate and filter modules strictly."""
        self.validation_errors = []
        
        # Filter out invalid modules
        valid_modules = self._filter_invalid_modules(modules)
        
        # Validate schema
        self.schema_valid = self._validate_schema(valid_modules)
        
        # Validate grounding
        if source_content:
            self.grounding_score = self._validate_grounding(valid_modules, source_content)
        
        # Check for placeholders
        has_placeholders = self._check_placeholders(valid_modules)
        
        # Check description quality
        has_invalid_descriptions = self._check_description_quality(valid_modules)
        
        is_valid = (
            self.schema_valid and
            self.grounding_score >= 0.8 and  # Allow 80% grounding
            not has_placeholders and
            not has_invalid_descriptions and
            len(valid_modules) > 0
        )
        
        result = ExtractionResult(
            modules=valid_modules,
            grounding_score=self.grounding_score,
            schema_valid=self.schema_valid,
            duplicate_rate=0.0
        )
        
        return is_valid, result
    
    def _filter_invalid_modules(self, modules: List[Module]) -> List[Module]:
        """Filter out modules with invalid names or descriptions."""
        valid = []
        
        for module in modules:
            # Check module name
            name_lower = module.module.lower()
            if any(bl in name_lower for bl in self.MODULE_NAME_BLACKLIST):
                self.validation_errors.append(f"Filtered module '{module.module}': blacklisted name")
                continue
            
            # Reject names starting with numbers
            if re.match(r'^\d', module.module):
                self.validation_errors.append(f"Filtered module '{module.module}': starts with number")
                continue
            
            # Reject names starting with letter + period (like "A. " or "B. ")
            if re.match(r'^[A-Za-z]\.\s', module.module):
                self.validation_errors.append(f"Filtered module '{module.module}': starts with letter prefix")
                continue
            
            # Check description quality
            if not self._is_valid_description(module.Description):
                self.validation_errors.append(f"Filtered module '{module.module}': invalid description")
                continue
            
            # Filter invalid submodules
            valid_submodules = {}
            for sub_name, sub_desc in module.Submodules.items():
                if self._is_valid_submodule(sub_name, sub_desc):
                    valid_submodules[sub_name] = sub_desc
            
            valid.append(Module(
                module=module.module,
                Description=module.Description,
                Submodules=valid_submodules
            ))
        
        return valid
    
    def _is_valid_description(self, description: str) -> bool:
        """Check if description is valid."""
        if not description or len(description.strip()) < 20:
            return False
        
        # Check for invalid patterns
        desc_lower = description.lower()
        for pattern in self.INVALID_DESCRIPTION_PATTERNS:
            if re.search(pattern, desc_lower):
                return False
        
        # Must be a coherent sentence (has subject and verb indicators)
        words = description.split()
        if len(words) < 4:
            return False
        
        # Must end with proper punctuation
        desc_stripped = description.strip()
        if not desc_stripped.endswith(('.', '!', '?')):
            return False
        
        # Reject descriptions that look truncated (end with "vs." or similar)
        if desc_stripped.endswith(' vs.') or desc_stripped.endswith(' e.g.'):
            return False
        
        return True
    
    def _is_valid_submodule(self, name: str, description: str) -> bool:
        """Check if submodule is valid."""
        # Name checks
        name_lower = name.lower()
        if any(bl in name_lower for bl in self.MODULE_NAME_BLACKLIST):
            return False
        
        if len(name) < 3 or len(name) > 100:
            return False
        
        # Description checks
        if not description or len(description.strip()) < 15:
            return False
        
        if '\n' in description:
            return False
        
        return True
    
    def _validate_schema(self, modules: List[Module]) -> bool:
        """Validate modules against schema."""
        try:
            for module in modules:
                if not module.module or not module.Description:
                    return False
                if not isinstance(module.Submodules, dict):
                    return False
            return True
        except Exception as e:
            self.validation_errors.append(f"Schema error: {str(e)}")
            return False
    
    def _validate_grounding(self, modules: List[Module], source_content: Dict[str, List[str]]) -> float:
        """Validate grounding with relaxed threshold."""
        if not modules:
            return 1.0
        
        grounded_count = 0
        for module in modules:
            content = source_content.get(module.module, [])
            # Accept if description or name is grounded, or no source available
            if is_grounded(module.Description, content) or is_grounded(module.module, content) or not content:
                grounded_count += 1
        
        return grounded_count / len(modules)
    
    def _check_placeholders(self, modules: List[Module]) -> bool:
        """Check for placeholder text."""
        for module in modules:
            desc_lower = module.Description.lower()
            for placeholder in self.PLACEHOLDERS:
                if placeholder.lower() in desc_lower:
                    self.validation_errors.append(f"Module '{module.module}' contains placeholder")
                    return True
        return False
    
    def _check_description_quality(self, modules: List[Module]) -> bool:
        """Check description quality."""
        for module in modules:
            # Must be a complete sentence
            desc = module.Description.strip()
            if not desc.endswith(('.', '!', '?')):
                # Allow if it's a reasonable phrase
                if len(desc) < 30:
                    self.validation_errors.append(f"Module '{module.module}' has incomplete description")
                    return True
        return False
    
    def to_json(self, modules: List[Module]) -> str:
        output = [{"module": m.module, "Description": m.Description, "Submodules": m.Submodules} for m in modules]
        return json.dumps(output, indent=2)
    
    def get_validation_errors(self) -> List[str]:
        return self.validation_errors
    
    def blocks_release(self) -> bool:
        return len([e for e in self.validation_errors if 'Filtered' not in e]) > 0
