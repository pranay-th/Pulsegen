# Module Extraction AI Agent

An autonomous AI system for extracting functional modules from product documentation with strict grounding and validation constraints.

## Design Overview

This system implements a multi-agent pipeline that crawls documentation, infers module hierarchy, generates grounded descriptions, deduplicates semantically similar modules, and validates output quality.

### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Module Extraction Pipeline                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐   ┌──────────┐   ┌───────────┐   ┌────────────┐  │
│  │ Crawler  │──▶│ Cleaner  │──▶│ Archetype │──▶│ Hierarchy  │  │
│  │  Agent   │   │  Agent   │   │   Agent   │   │   Agent    │  │
│  └──────────┘   └──────────┘   └───────────┘   └────────────┘  │
│       │              │              │                │          │
│       ▼              ▼              ▼                ▼          │
│   raw_html     normalized      doc_type        module           │
│                  pages                        candidates        │
│                                                     │           │
│                              ┌───────────┐          │           │
│                              │Description│◀─────────┘           │
│                              │   Agent   │                      │
│                              └───────────┘                      │
│                                    │                            │
│                                    ▼                            │
│                              ┌───────────┐                      │
│                              │  Dedup    │                      │
│                              │  Agent    │                      │
│                              └───────────┘                      │
│                                    │                            │
│                                    ▼                            │
│                              ┌───────────┐                      │
│                              │Eligibility│                      │
│                              │   Gate    │                      │
│                              └───────────┘                      │
│                                    │                            │
│                                    ▼                            │
│                              ┌───────────┐                      │
│                              │Validation │                      │
│                              │  Agent    │                      │
│                              └───────────┘                      │
│                                    │                            │
│                                    ▼                            │
│                              output/*.json                      │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Phases

1. **crawl_and_clean**: Crawl documentation pages and normalize content
   - Must pass: no_duplicate_pages, normalized_structure_exists

2. **archetype_detection**: Classify documentation type (SaaS, CLI, API, etc.)
   - Determines abstraction level and filtering rules

3. **hierarchy_inference**: Identify module structure from content
   - Must pass: modules_identified, no_over_fragmentation

4. **description_generation**: Generate grounded descriptions
   - Must pass: grounded_text_only (zero hallucination)

5. **deduplication**: Remove semantically similar modules
   - Must pass: duplicate_rate < 5%

6. **eligibility_gate**: Final module filtering
   - Drops reference artifacts, CLI flags, meta terms
   - Zero modules is a valid outcome

7. **validation**: Final quality gate
   - Must pass: schema_compliance == 100%

### Agents

| Agent | Role | Input | Output |
|-------|------|-------|--------|
| CrawlerAgent | Crawl documentation | Web URLs | Raw HTML |
| CleanerAgent | Normalize content | Raw HTML | Normalized pages |
| ArchetypeAgent | Classify doc type | Normalized pages | Doc archetype |
| HierarchyAgent | Infer structure | Normalized pages | Module candidates |
| DescriptionAgent | Generate descriptions | Module candidates | Module descriptions |
| DeduplicationAgent | Semantic merge | Modules | Deduplicated modules |
| EligibilityGateAgent | Filter reference artifacts | Modules | Eligible modules |
| ValidationAgent | Final gatekeeper | Modules | Validated output |

### Constraints

**Hard Constraints:**
- No external knowledge
- No hallucinated descriptions
- No placeholder text
- No cross-domain merging
- Strict JSON output

**Soft Constraints:**
- Prefer fewer modules
- Prefer high recall
- Avoid miscellaneous modules

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Command Line

```python
from module_extractor import extract_modules

result = extract_modules(
    url="https://docs.example.com",
    output_path="output/modules.json"
)
```

### Streamlit App

```bash
streamlit run app.py
```

### Programmatic

```python
from module_extractor import ModuleExtractor

extractor = ModuleExtractor(
    base_url="https://docs.example.com",
    max_pages=100,
    similarity_threshold=0.82
)

result = extractor.extract_from_url("https://docs.example.com")
extractor.save_output("output/modules.json")
```

## Output Schema

```json
[
  {
    "module": "string",
    "Description": "string",
    "Submodules": {
      "string": "string"
    }
  }
]
```

## Project Structure

```
module-extractor/
├── agents/
│   ├── __init__.py
│   ├── archetype_agent.py
│   ├── crawler_agent.py
│   ├── cleaner_agent.py
│   ├── hierarchy_agent.py
│   ├── description_agent.py
│   ├── deduplication_agent.py
│   ├── eligibility_gate_agent.py
│   └── validation_agent.py
├── core/
│   ├── __init__.py
│   ├── models.py
│   └── utils.py
├── output/
│   └── modules.json
├── app.py
├── module_extractor.py
├── README.md
└── requirements.txt
```

## Known Limitations

- **JavaScript-rendered sites**: Sites that require JavaScript execution are not supported (crawler uses static HTML parsing)
- **Cloudflare/Bot protection**: Sites with aggressive bot protection may block crawling
- **Reference-heavy documentation**: CLI references, API endpoint lists, and configuration guides may yield zero modules (by design - these are reference artifacts, not capability modules)
- **Large documentation sites**: Very large sites (>200 pages) may require multiple runs with different starting URLs
- **Non-English content**: Optimized for English documentation; other languages may have reduced accuracy

## Design Decisions

- **Zero modules is valid**: The eligibility gate may filter all modules if the documentation consists entirely of reference artifacts
- **Strict grounding**: Descriptions must be derived from source content; no external knowledge or hallucination
- **Archetype-aware filtering**: Different documentation types (SaaS, CLI, API) have different eligibility rules
- **Semantic deduplication**: Modules with >82% semantic similarity are merged to avoid redundancy

## Evaluation Criteria

| Metric | Target |
|--------|--------|
| Grounding | 1.0 (100%) |
| Schema compliance | 1.0 (100%) |
| Duplication rate | ≤ 0.05 (5%) |
| Clarity | ≥ 0.9 (90%) |

## License

MIT
