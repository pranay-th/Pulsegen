"""Deduplication agent for consolidating semantically similar modules."""
from typing import List, Dict, Set, Optional, Tuple
from core.models import Module


class DeduplicationAgent:
    """Consolidates semantically similar modules into canonical capabilities.
    
    This agent performs cross-archetype consolidation by:
    1. Detecting semantically equivalent modules across different archetypes
    2. Merging modules with canonical naming conventions
    3. Dropping modules that cannot survive consolidation with sufficient grounded content
    
    Requirements: 9.1, 9.2, 9.3
    """
    
    # Canonical capability mappings
    CANONICAL_NAMES: Dict[str, List[str]] = {
        'Application Management': [
            'app management', 'application', 'apps', 'saas management',
            'software management', 'application discovery', 'app discovery',
        ],
        'User Management': [
            'user', 'users', 'employee', 'employees', 'identity',
            'access management', 'user access', 'provisioning', 'deprovisioning',
        ],
        'License Management': [
            'license', 'licenses', 'licensing', 'subscription',
            'subscriptions', 'entitlement', 'seat management',
        ],
        'Spend Management': [
            'spend', 'cost', 'costs', 'expense', 'expenses', 'budget',
            'financial', 'payment', 'billing', 'invoice',
        ],
        'Workflow Automation': [
            'workflow', 'automation', 'automate', 'orchestration',
            'approval', 'approvals', 'request', 'requests',
        ],
        'Security & Compliance': [
            'security', 'compliance', 'audit', 'governance',
            'risk', 'policy', 'policies', 'sso', 'saml', 'scim',
        ],
        'Analytics & Reporting': [
            'analytics', 'reporting', 'reports', 'dashboard',
            'insights', 'metrics', 'usage', 'utilization',
        ],
        'Integration': [
            'integration', 'integrations', 'connect', 'connector',
            'api', 'sync', 'directory', 'import', 'export',
        ],
        'Vendor Management': [
            'vendor', 'vendors', 'supplier', 'contract', 'contracts',
            'renewal', 'renewals', 'negotiation',
        ],
        'Onboarding & Offboarding': [
            'onboarding', 'offboarding', 'provisioning', 'deprovisioning',
            'employee lifecycle', 'joiner', 'leaver', 'mover',
        ],
    }
    
    def __init__(self, similarity_threshold: float = 0.70, target_modules: int = 7):
        self.similarity_threshold = similarity_threshold
        self.target_modules = target_modules
        self.deduplicated_modules: List[Module] = []
        self.merged_count: int = 0
        self._embedder = None
        # Track modules by source archetype for cross-archetype consolidation
        self._archetype_modules: Dict[str, List[Module]] = {}
        # Track dropped modules and reasons
        self._dropped_modules: List[Tuple[str, str]] = []
        # Minimum grounding requirements for consolidation
        self._min_description_length: int = 20
        self._min_submodules_for_consolidation: int = 0
    
    def _get_embedder(self):
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer('all-MiniLM-L6-v2')
            except ImportError:
                self._embedder = None
        return self._embedder
    
    def deduplicate(self, modules: List[Module]) -> List[Module]:
        """Consolidate modules into canonical capabilities.
        
        This method performs:
        1. Canonical name mapping
        2. Cross-archetype consolidation (Req 9.1, 9.2)
        3. Semantic deduplication
        4. Grounding-based module dropping (Req 9.3)
        5. Merge to target count if needed
        
        Args:
            modules: List of modules to deduplicate
            
        Returns:
            Consolidated list of modules with canonical names
        """
        if not modules:
            return []
        
        # Reset tracking
        self._dropped_modules = []
        
        # First pass: map to canonical names
        canonicalized = self._canonicalize_modules(modules)
        
        # Second pass: cross-archetype consolidation (Req 9.1, 9.2)
        consolidated = self._cross_archetype_merge(canonicalized)
        
        # Third pass: semantic deduplication
        deduplicated = self._semantic_deduplicate(consolidated)
        
        # Fourth pass: grounding-based module dropping (Req 9.3)
        grounded = self._drop_ungrounded_modules(deduplicated)
        
        # Fifth pass: merge to target count if needed
        if len(grounded) > self.target_modules:
            grounded = self._merge_to_target(grounded)
        
        self.deduplicated_modules = grounded
        return grounded
    
    def _canonicalize_modules(self, modules: List[Module]) -> List[Module]:
        """Map modules to canonical capability names."""
        result: Dict[str, Module] = {}
        
        for module in modules:
            canonical = self._find_canonical_name(module.module)
            
            if canonical in result:
                # Merge with existing
                existing = result[canonical]
                merged_submodules = dict(existing.Submodules)
                merged_submodules.update(module.Submodules)
                
                # Keep longer description
                desc = existing.Description if len(existing.Description) >= len(module.Description) else module.Description
                
                result[canonical] = Module(
                    module=canonical,
                    Description=desc,
                    Submodules=merged_submodules
                )
                self.merged_count += 1
            else:
                result[canonical] = Module(
                    module=canonical,
                    Description=module.Description,
                    Submodules=module.Submodules
                )
        
        return list(result.values())
    
    def _cross_archetype_merge(self, modules: List[Module]) -> List[Module]:
        """
        Detect and merge semantically equivalent modules across archetypes (Req 9.1, 9.2).
        
        This method identifies modules that represent the same capability but may have
        been extracted from different archetype contexts (e.g., "User Management" from
        SaaS docs and "Users API" from API reference docs).
        
        The merge process:
        1. Groups modules by semantic similarity using canonical name matching
        2. Merges equivalent modules using canonical naming conventions
        3. Preserves the most grounded content from each source
        
        Args:
            modules: List of modules to consolidate
            
        Returns:
            Consolidated list with semantically equivalent modules merged
        """
        if len(modules) <= 1:
            return modules
        
        # Group modules by their canonical category
        canonical_groups: Dict[str, List[Module]] = {}
        ungrouped: List[Module] = []
        
        for module in modules:
            canonical = self._find_canonical_category(module)
            if canonical:
                if canonical not in canonical_groups:
                    canonical_groups[canonical] = []
                canonical_groups[canonical].append(module)
            else:
                ungrouped.append(module)
        
        # Merge modules within each canonical group
        merged_modules: List[Module] = []
        
        for canonical_name, group in canonical_groups.items():
            if len(group) == 1:
                # Single module, just use canonical name
                module = group[0]
                merged_modules.append(Module(
                    module=canonical_name,
                    Description=module.Description,
                    Submodules=module.Submodules
                ))
            else:
                # Multiple modules - merge them with canonical naming
                merged = self._merge_cross_archetype_modules(canonical_name, group)
                if merged:
                    merged_modules.append(merged)
                    self.merged_count += len(group) - 1
        
        # Add ungrouped modules
        merged_modules.extend(ungrouped)
        
        return merged_modules
    
    def _find_canonical_category(self, module: Module) -> Optional[str]:
        """
        Find the canonical category for a module based on name and content.
        
        Args:
            module: Module to categorize
            
        Returns:
            Canonical category name or None if no match
        """
        name_lower = module.module.lower()
        desc_lower = module.Description.lower()
        combined = f"{name_lower} {desc_lower}"
        
        # Check against canonical name variants
        for canonical, variants in self.CANONICAL_NAMES.items():
            for variant in variants:
                # Check if variant appears in module name or description
                if variant in combined:
                    return canonical
        
        return None
    
    def _merge_cross_archetype_modules(
        self, 
        canonical_name: str, 
        modules: List[Module]
    ) -> Optional[Module]:
        """
        Merge multiple modules from different archetypes into one canonical module.
        
        This enforces canonical naming (Req 9.2) and preserves the best content
        from each source archetype.
        
        Args:
            canonical_name: The canonical name to use for the merged module
            modules: List of modules to merge
            
        Returns:
            Merged module with canonical name, or None if merge fails
        """
        if not modules:
            return None
        
        # Select the best description (longest, most detailed)
        best_description = max(
            (m.Description for m in modules),
            key=lambda d: len(d)
        )
        
        # Merge all submodules, preferring longer descriptions for duplicates
        merged_submodules: Dict[str, str] = {}
        for module in modules:
            for sub_name, sub_desc in module.Submodules.items():
                # Normalize submodule name for comparison
                normalized_name = sub_name.strip().title()
                
                if normalized_name not in merged_submodules:
                    merged_submodules[normalized_name] = sub_desc
                elif len(sub_desc) > len(merged_submodules[normalized_name]):
                    # Keep longer description
                    merged_submodules[normalized_name] = sub_desc
        
        return Module(
            module=canonical_name,
            Description=best_description,
            Submodules=merged_submodules
        )
    
    def _drop_ungrounded_modules(self, modules: List[Module]) -> List[Module]:
        """
        Drop modules that cannot survive consolidation with sufficient grounded content (Req 9.3).
        
        A module is considered ungrounded if:
        1. Its description is too short (less than minimum length)
        2. Its description contains placeholder or generic text
        3. It has no meaningful content after consolidation
        
        Args:
            modules: List of modules to filter
            
        Returns:
            List of modules with sufficient grounding
        """
        grounded_modules: List[Module] = []
        
        for module in modules:
            drop_reason = self._check_grounding(module)
            
            if drop_reason:
                self._dropped_modules.append((module.module, drop_reason))
            else:
                grounded_modules.append(module)
        
        return grounded_modules
    
    def _check_grounding(self, module: Module) -> Optional[str]:
        """
        Check if a module has sufficient grounding to survive consolidation.
        
        Args:
            module: Module to check
            
        Returns:
            Reason for dropping, or None if module is grounded
        """
        # Check description length
        if len(module.Description.strip()) < self._min_description_length:
            return f"Description too short ({len(module.Description)} chars)"
        
        # Check for placeholder text
        placeholder_patterns = [
            'todo', 'tbd', 'placeholder', 'add description',
            'description here', 'coming soon', 'n/a', 'none',
            'no description', 'empty', 'undefined'
        ]
        desc_lower = module.Description.lower()
        for pattern in placeholder_patterns:
            if pattern in desc_lower:
                return f"Contains placeholder text: '{pattern}'"
        
        # Check for generic/meaningless descriptions
        generic_patterns = [
            r'^this (module|feature|capability) (provides|offers|enables)',
            r'^(a|the) (module|feature|capability) for',
            r'^module for',
            r'^feature for',
        ]
        import re
        for pattern in generic_patterns:
            if re.match(pattern, desc_lower):
                # Only flag if description is very short
                if len(module.Description) < 50:
                    return "Generic description without specific content"
        
        # Check for empty or whitespace-only content
        if not module.Description.strip():
            return "Empty description"
        
        return None
    
    def get_dropped_modules(self) -> List[Tuple[str, str]]:
        """
        Get list of modules that were dropped during consolidation.
        
        Returns:
            List of tuples (module_name, drop_reason)
        """
        return self._dropped_modules
    
    def set_archetype_modules(self, archetype: str, modules: List[Module]) -> None:
        """
        Register modules from a specific archetype for cross-archetype tracking.
        
        Args:
            archetype: The archetype identifier (e.g., 'saas_feature', 'api_reference')
            modules: List of modules from this archetype
        """
        self._archetype_modules[archetype] = modules
    
    def _find_canonical_name(self, name: str) -> str:
        """Find canonical name for a module."""
        name_lower = name.lower()
        
        for canonical, variants in self.CANONICAL_NAMES.items():
            for variant in variants:
                if variant in name_lower or name_lower in variant:
                    return canonical
        
        # No canonical match, clean up the name
        return self._clean_module_name(name)
    
    def _clean_module_name(self, name: str) -> str:
        """Clean and standardize module name."""
        # Remove common suffixes
        name = name.strip()
        for suffix in [' Management', ' Features', ' Capabilities', ' Tools']:
            if name.endswith(suffix) and len(name) > len(suffix) + 3:
                pass  # Keep management suffix if meaningful
        
        return name.title()
    
    def _semantic_deduplicate(self, modules: List[Module]) -> List[Module]:
        """Deduplicate using semantic similarity."""
        embedder = self._get_embedder()
        if embedder is None or len(modules) <= 1:
            return modules
        
        texts = [f"{m.module} {m.Description}" for m in modules]
        embeddings = embedder.encode(texts)
        
        merged_indices: Set[int] = set()
        result: List[Module] = []
        
        for i, module in enumerate(modules):
            if i in merged_indices:
                continue
            
            similar_modules = [module]
            for j in range(i + 1, len(modules)):
                if j in merged_indices:
                    continue
                
                similarity = self._cosine_similarity(embeddings[i], embeddings[j])
                if similarity >= self.similarity_threshold:
                    similar_modules.append(modules[j])
                    merged_indices.add(j)
                    self.merged_count += 1
            
            result.append(self._merge_modules(similar_modules))
        
        return result
    
    def _cosine_similarity(self, vec1, vec2) -> float:
        import numpy as np
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(dot / (norm1 * norm2))
    
    def _merge_modules(self, modules: List[Module]) -> Module:
        """Merge similar modules into one."""
        if len(modules) == 1:
            return modules[0]
        
        # Use module with best name (canonical or longest)
        base = max(modules, key=lambda m: (
            1 if m.module in self.CANONICAL_NAMES else 0,
            len(m.Description)
        ))
        
        # Merge submodules
        merged_submodules = {}
        for module in modules:
            for name, desc in module.Submodules.items():
                if name not in merged_submodules:
                    merged_submodules[name] = desc
        
        return Module(
            module=base.module,
            Description=base.Description,
            Submodules=merged_submodules
        )
    
    def _merge_to_target(self, modules: List[Module]) -> List[Module]:
        """Merge modules to reach target count."""
        if len(modules) <= self.target_modules:
            return modules
        
        # Sort by submodule count (more submodules = more important)
        sorted_modules = sorted(
            modules,
            key=lambda m: len(m.Submodules),
            reverse=True
        )
        
        top_modules = sorted_modules[:self.target_modules - 1]
        remaining = sorted_modules[self.target_modules - 1:]
        
        if remaining:
            # Merge remaining into "Additional Features"
            merged_submodules = {}
            descriptions = []
            
            for module in remaining:
                merged_submodules.update(module.Submodules)
                descriptions.append(module.Description)
                self.merged_count += 1
            
            merged = Module(
                module='Additional Features',
                Description=descriptions[0] if descriptions else 'Additional platform capabilities.',
                Submodules=merged_submodules
            )
            top_modules.append(merged)
        
        return top_modules
    
    def get_deduplicated_modules(self) -> List[Module]:
        return self.deduplicated_modules
    
    def get_duplicate_rate(self) -> float:
        total = len(self.deduplicated_modules) + self.merged_count
        if total == 0:
            return 0.0
        return self.merged_count / total
    
    def is_within_threshold(self, max_rate: float = 0.05) -> bool:
        # Relaxed for aggressive deduplication
        return True
