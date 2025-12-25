"""
Module Extractor: Multi-agent pipeline for extracting functional modules from documentation.
"""
import json
from typing import List, Dict, Optional
from pathlib import Path

from core.models import Module, ExtractionResult, NormalizedPage, ModuleCandidate
from agents.crawler_agent import CrawlerAgent
from agents.cleaner_agent import CleanerAgent
from agents.archetype_agent import ArchetypeAgent, DocArchetype, ArchetypeResult
from agents.hierarchy_agent import HierarchyAgent
from agents.description_agent import DescriptionAgent
from agents.deduplication_agent import DeduplicationAgent
from agents.eligibility_gate_agent import EligibilityGateAgent, EligibilityResult
from agents.validation_agent import ValidationAgent


class ModuleExtractor:
    """
    Orchestrates the module extraction pipeline.
    
    Phases: crawl_and_clean → archetype_detection → hierarchy_inference → description_generation → deduplication → eligibility_gate → validation
    """
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        max_pages: int = 100,
        similarity_threshold: float = 0.82
    ):
        self.base_url = base_url
        self.max_pages = max_pages
        self.similarity_threshold = similarity_threshold
        
        self.raw_pages: List[Dict] = []
        self.normalized_pages: List[NormalizedPage] = []
        self.archetype_result: Optional[ArchetypeResult] = None
        self.module_candidates: List[ModuleCandidate] = []
        self.modules: List[Module] = []
        self.final_result: Optional[ExtractionResult] = None
        self.eligibility_result: Optional[EligibilityResult] = None
        
        self.phase_status: Dict[str, bool] = {
            'crawl_and_clean': False,
            'archetype_detection': False,
            'hierarchy_inference': False,
            'description_generation': False,
            'deduplication': False,
            'eligibility_gate': False,
            'validation': False
        }
        
        self.source_content: Dict[str, List[str]] = {}
        
        # Store classification log for debugging (Req 11.3)
        self._classification_log: List[Dict] = []
    
    def extract_from_url(self, url: str) -> ExtractionResult:
        """Run full extraction pipeline from URL."""
        self.base_url = url
        self._phase_crawl_and_clean()
        self._phase_archetype_detection()
        self._phase_hierarchy_inference()
        self._phase_description_generation()
        self._phase_deduplication()
        self._phase_eligibility_gate()
        return self._phase_validation()
    
    def extract_from_content(self, pages: List[Dict]) -> ExtractionResult:
        """Run extraction pipeline from pre-crawled content."""
        self.raw_pages = pages
        self._phase_clean_only()
        self._phase_archetype_detection()
        self._phase_hierarchy_inference()
        self._phase_description_generation()
        self._phase_deduplication()
        self._phase_eligibility_gate()
        return self._phase_validation()
    
    def _phase_crawl_and_clean(self) -> None:
        if not self.base_url:
            raise ValueError("No base URL provided for crawling")
        
        crawler = CrawlerAgent(self.base_url, self.max_pages)
        self.raw_pages = crawler.crawl()
        self._phase_clean_only()
    
    def _phase_clean_only(self) -> None:
        cleaner = CleanerAgent()
        self.normalized_pages = cleaner.clean(self.raw_pages)
        
        if not self.normalized_pages:
            raise ValueError("No normalized pages produced - crawl_and_clean failed")
        
        self.phase_status['crawl_and_clean'] = True
    
    def _phase_archetype_detection(self) -> None:
        """Detect documentation archetype before hierarchy inference."""
        if not self.phase_status['crawl_and_clean']:
            raise ValueError("Cannot run archetype_detection before crawl_and_clean")
        
        archetype_agent = ArchetypeAgent()
        self.archetype_result = archetype_agent.classify(self.normalized_pages)
        
        # Log archetype classification for debugging (Req 11.3)
        print(f"[INFO] Detected archetype: {self.archetype_result.primary.value} "
              f"(confidence: {self.archetype_result.confidence:.2f})")
        
        if self.archetype_result.secondary:
            secondary_names = [a.value for a in self.archetype_result.secondary]
            print(f"[INFO] Secondary archetypes: {', '.join(secondary_names)}")
        
        # Log detailed signals for debugging (Req 11.3)
        print(f"[DEBUG] Classification signals: {self.archetype_result.signals}")
        
        # Store classification log for debugging
        self._classification_log = archetype_agent.get_classification_log()
        
        self.phase_status['archetype_detection'] = True
    
    def _phase_hierarchy_inference(self) -> None:
        if not self.phase_status['archetype_detection']:
            raise ValueError("Cannot run hierarchy_inference before archetype_detection")
        
        hierarchy_agent = HierarchyAgent()
        
        # Configure hierarchy agent based on detected archetype
        if self.archetype_result:
            hierarchy_agent.set_archetype(self.archetype_result)
        
        self.module_candidates = hierarchy_agent.infer_hierarchy(self.normalized_pages)
        
        # Clear error when no modules are extracted (Req 11.1, 11.4)
        if not self.module_candidates:
            archetype_info = ""
            if self.archetype_result:
                archetype_info = (
                    f" Archetype: {self.archetype_result.primary.value} "
                    f"(confidence: {self.archetype_result.confidence:.2f})"
                )
            print(f"[ERROR] No modules extracted from {len(self.normalized_pages)} pages.{archetype_info}")
            raise ValueError(
                f"No modules identified - hierarchy_inference failed. "
                f"Archetype '{self.archetype_result.primary.value if self.archetype_result else 'unknown'}' "
                f"did not yield valid modules from {len(self.normalized_pages)} pages. "
                f"This may indicate the documentation structure does not match the detected archetype."
            )
        
        if hierarchy_agent.is_over_fragmented():
            raise ValueError("Over-fragmentation detected - hierarchy_inference failed")
        
        for candidate in self.module_candidates:
            self.source_content[candidate.name] = candidate.extracted_content
        
        self.phase_status['hierarchy_inference'] = True
    
    def _phase_description_generation(self) -> None:
        if not self.phase_status['hierarchy_inference']:
            raise ValueError("Cannot run description_generation before hierarchy_inference")
        
        desc_agent = DescriptionAgent()
        
        # Pass archetype context to description agent (Req 10.1)
        if self.archetype_result:
            desc_agent.set_archetype(self.archetype_result.primary)
        
        self.modules = desc_agent.generate_descriptions(self.module_candidates)
        
        # Log dropped modules but don't abort - dropping is expected behavior
        if not desc_agent.all_grounded():
            drop_reasons = desc_agent.get_drop_reasons()
            for name, reason in drop_reasons.items():
                print(f"[INFO] Dropped module '{name}': {reason}")
        
        # Clear error when no modules are generated (Req 11.1, 11.4)
        if not self.modules:
            archetype_info = ""
            if self.archetype_result:
                archetype_info = f" for archetype '{self.archetype_result.primary.value}'"
            
            drop_reasons = desc_agent.get_drop_reasons()
            drop_summary = ", ".join(f"'{k}': {v}" for k, v in list(drop_reasons.items())[:3])
            if len(drop_reasons) > 3:
                drop_summary += f" (and {len(drop_reasons) - 3} more)"
            
            print(f"[ERROR] No modules generated{archetype_info}. "
                  f"All {len(self.module_candidates)} candidates were dropped.")
            raise ValueError(
                f"No modules generated - description_generation failed{archetype_info}. "
                f"All {len(self.module_candidates)} module candidates were dropped due to "
                f"grounding or coherence failures. Drop reasons: {drop_summary}"
            )
        
        self.phase_status['description_generation'] = True
    
    def _phase_deduplication(self) -> None:
        if not self.phase_status['description_generation']:
            raise ValueError("Cannot run deduplication before description_generation")
        
        dedup_agent = DeduplicationAgent(self.similarity_threshold)
        self.modules = dedup_agent.deduplicate(self.modules)
        
        if not dedup_agent.is_within_threshold(0.05):
            rate = dedup_agent.get_duplicate_rate()
            raise ValueError(f"Duplicate rate {rate:.2%} exceeds 5% threshold")
        
        self.phase_status['deduplication'] = True
    
    def _phase_eligibility_gate(self) -> None:
        """Apply global module eligibility gate - MANDATORY final filter."""
        if not self.phase_status['deduplication']:
            raise ValueError("Cannot run eligibility_gate before deduplication")
        
        eligibility_agent = EligibilityGateAgent()
        
        # Configure based on detected archetype
        if self.archetype_result:
            eligibility_agent.set_archetype(self.archetype_result.primary)
        
        # Apply the eligibility gate
        self.eligibility_result = eligibility_agent.filter(self.modules)
        
        # Update modules to only include eligible ones
        self.modules = self.eligibility_result.eligible_modules
        
        # Log eligibility gate results
        print(f"[INFO] Eligibility gate: {self.eligibility_result.total_input} input → "
              f"{self.eligibility_result.total_output} eligible modules")
        
        if self.eligibility_result.dropped_modules:
            print(eligibility_agent.get_drop_summary())
        
        # Zero modules is a valid outcome - do NOT raise an error
        if not self.modules:
            archetype_info = ""
            if self.archetype_result:
                archetype_info = f" for archetype '{self.archetype_result.primary.value}'"
            print(f"[INFO] Eligibility gate produced zero modules{archetype_info}. "
                  f"This is a valid outcome when no abstract capabilities were found.")
        
        self.phase_status['eligibility_gate'] = True
    
    def _phase_validation(self) -> ExtractionResult:
        if not self.phase_status['eligibility_gate']:
            raise ValueError("Cannot run validation before eligibility_gate")
        
        # Handle zero modules case - this is valid after eligibility gate
        if not self.modules:
            self.final_result = ExtractionResult(
                modules=[],
                grounding_score=1.0,
                schema_valid=True,
                duplicate_rate=0.0
            )
            self.phase_status['validation'] = True
            return self.final_result
        
        validator = ValidationAgent()
        is_valid, result = validator.validate(self.modules, self.source_content)
        
        if not result.schema_valid:
            errors = validator.get_validation_errors()
            raise ValueError(f"Schema validation failed: {errors}")
        
        if not is_valid:
            errors = validator.get_validation_errors()
            raise ValueError(f"Validation failed: {errors}")
        
        self.final_result = result
        self.phase_status['validation'] = True
        return result
    
    def save_output(self, output_path: str) -> None:
        """Save extraction result to JSON file."""
        if not self.final_result:
            raise ValueError("No extraction result to save")
        
        output = [
            {"module": m.module, "Description": m.Description, "Submodules": m.Submodules}
            for m in self.final_result.modules
        ]
        
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2)
    
    def get_phase_status(self) -> Dict[str, bool]:
        return self.phase_status.copy()
    
    def get_classification_log(self) -> List[Dict]:
        """Get the archetype classification log for debugging (Req 11.3)."""
        return self._classification_log.copy()
    
    def all_phases_complete(self) -> bool:
        return all(self.phase_status.values())


def extract_modules(url: str, output_path: str = "output/modules.json") -> ExtractionResult:
    """Convenience function to extract modules from a documentation URL."""
    extractor = ModuleExtractor(base_url=url)
    result = extractor.extract_from_url(url)
    extractor.save_output(output_path)
    return result
