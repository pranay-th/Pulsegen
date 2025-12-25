"""Streamlit web interface for module extraction."""
import streamlit as st
import json
from typing import List, Dict

from module_extractor import ModuleExtractor
from core.models import Module


def render_header():
    """Render the application header with title and description."""
    st.title("📚 Documentation Module Extractor")
    st.markdown(
        "Extract functional modules from product documentation. "
        "Provide a documentation URL to automatically identify capability areas, "
        "features, and their relationships."
    )
    st.divider()


# Human-readable phase name mapping for progress feedback
PHASE_DESCRIPTIONS = {
    "crawl_and_clean": "Crawling documentation pages and cleaning content...",
    "clean_only": "Cleaning and normalizing content...",
    "archetype_detection": "Detecting documentation archetype...",
    "hierarchy": "Analyzing structure and inferring module hierarchy...",
    "description": "Generating module descriptions...",
    "deduplication": "Identifying and removing duplicate modules...",
    "eligibility_gate": "Applying module eligibility gate...",
    "validation": "Validating extraction results...",
}


def get_phase_description(phase: str) -> str:
    """Get human-readable description for a phase name."""
    return PHASE_DESCRIPTIONS.get(phase, phase)


def main():
    st.set_page_config(page_title="Module Extractor", page_icon="📚", layout="wide")
    
    # Header Section
    render_header()
    
    with st.sidebar:
        st.header("Configuration")
        max_pages = st.slider("Max Pages to Crawl", 10, 200, 50)
        similarity_threshold = st.slider(
            "Deduplication Threshold", 0.5, 1.0, 0.82,
            help="Higher values = stricter deduplication"
        )
    
    # Input Section
    st.subheader("📥 Input")
    
    tab1, tab2 = st.tabs(["🌐 From URL", "📄 From Content"])
    
    with tab1:
        url = st.text_input(
            "Documentation URL",
            placeholder="https://docs.example.com/api",
            help="Enter the root URL of the documentation site to crawl. The extractor will follow links within the same domain to discover all documentation pages."
        )
        if st.button("🚀 Start Extraction", key="url_extract", type="primary"):
            if url:
                extract_from_url(url, max_pages, similarity_threshold)
            else:
                st.warning("Please enter a URL")
    
    with tab2:
        uploaded_file = st.file_uploader("Upload crawled content (JSON)", type=['json'])
        if uploaded_file:
            content = json.load(uploaded_file)
            if st.button("🚀 Start Extraction", key="file_extract", type="primary"):
                extract_from_content(content, similarity_threshold)


def extract_from_url(url: str, max_pages: int, threshold: float):
    extractor = ModuleExtractor(base_url=url, max_pages=max_pages, similarity_threshold=threshold)
    
    # Progress Section
    st.subheader("⏳ Progress")
    progress_bar = st.progress(0)
    status = st.empty()
    
    try:
        status.text(get_phase_description("crawl_and_clean"))
        progress_bar.progress(10)
        extractor._phase_crawl_and_clean()
        
        status.text(get_phase_description("archetype_detection"))
        progress_bar.progress(20)
        extractor._phase_archetype_detection()
        
        status.text(get_phase_description("hierarchy"))
        progress_bar.progress(40)
        extractor._phase_hierarchy_inference()
        
        status.text(get_phase_description("description"))
        progress_bar.progress(60)
        extractor._phase_description_generation()
        
        status.text(get_phase_description("deduplication"))
        progress_bar.progress(80)
        extractor._phase_deduplication()
        
        status.text(get_phase_description("eligibility_gate"))
        progress_bar.progress(85)
        extractor._phase_eligibility_gate()
        
        status.text(get_phase_description("validation"))
        progress_bar.progress(90)
        result = extractor._phase_validation()
        
        # Clear progress indicator after completion
        progress_bar.empty()
        status.empty()
        
        # Show clear completion indicator
        st.success("✅ Extraction complete!")
        
        extractor.save_output("output/modules.json")
        
        st.divider()
        display_results(result.modules)
        
    except Exception as e:
        progress_bar.empty()
        status.empty()
        st.error(f"Extraction failed: {str(e)}")


def extract_from_content(content: List[Dict], threshold: float):
    extractor = ModuleExtractor(similarity_threshold=threshold)
    
    # Progress Section
    st.subheader("⏳ Progress")
    progress_bar = st.progress(0)
    status = st.empty()
    
    try:
        extractor.raw_pages = content
        
        status.text(get_phase_description("clean_only"))
        progress_bar.progress(10)
        extractor._phase_clean_only()
        
        status.text(get_phase_description("archetype_detection"))
        progress_bar.progress(25)
        extractor._phase_archetype_detection()
        
        status.text(get_phase_description("hierarchy"))
        progress_bar.progress(45)
        extractor._phase_hierarchy_inference()
        
        status.text(get_phase_description("description"))
        progress_bar.progress(65)
        extractor._phase_description_generation()
        
        status.text(get_phase_description("deduplication"))
        progress_bar.progress(85)
        extractor._phase_deduplication()
        
        status.text(get_phase_description("eligibility_gate"))
        progress_bar.progress(90)
        extractor._phase_eligibility_gate()
        
        status.text(get_phase_description("validation"))
        progress_bar.progress(95)
        result = extractor._phase_validation()
        
        # Clear progress indicator after completion
        progress_bar.empty()
        status.empty()
        
        # Show clear completion indicator
        st.success("✅ Extraction complete!")
        
        extractor.save_output("output/modules.json")
        
        st.divider()
        display_results(result.modules)
        
    except Exception as e:
        progress_bar.empty()
        status.empty()
        st.error(f"Extraction failed: {str(e)}")


def display_results(modules: List[Module]):
    """Render extraction results in collapsible module cards."""
    # Results Section Header with module count
    st.subheader(f"📦 Extracted Modules ({len(modules)})")
    
    for module in modules:
        with st.expander(f"**{module.module}**", expanded=False):
            st.markdown(f"**Description:** {module.Description}")
            if module.Submodules:
                st.markdown("**Submodules:**")
                for name, desc in module.Submodules.items():
                    st.markdown(f"- **{name}**: {desc}")
    
    # Export Section
    render_export(modules)


def render_export(modules: List[Module]):
    """Render export options with download button and JSON preview."""
    st.divider()
    st.subheader("📤 Export")
    
    output = [
        {"module": m.module, "Description": m.Description, "Submodules": m.Submodules}
        for m in modules
    ]
    json_str = json.dumps(output, indent=2)
    
    st.download_button(
        "📥 Download JSON",
        data=json_str,
        file_name="modules.json",
        mime="application/json",
        type="primary"
    )
    
    with st.expander("🔍 View Raw JSON", expanded=False):
        st.code(json_str, language="json")


if __name__ == "__main__":
    main()
