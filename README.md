# GLEAM: Generalized Entity Matching with Adaptivity via Large Language Model

GLEAM is an end-to-end framework for generalized entity matching that unifies

(1) structure- and content-aware blocking,

(2) an adaptive connector for dynamic thresholding, and

(3) hierarchical LLM-based reasoning matching for final candidate selection.

![pipeline](./pipeline.png)

## Datasets
We evaluate on seven heterogeneous real-world datasets from the  [Machamp benchmark](https://github.com/megagonlabs/machamp), covering structured, semi-structured, and text-rich cases.

All datasets used in our experiments are included under `./data/`.
## Reproduction

### Environment Setup
    conda create -n gleam python=3.9
    const activate gleam
    pip install -r requirements.txt
Before running, set your own `api_key` in the configuration file or environment variables.
### Running the Pipeline
#### Structure- and Content-Aware Blocking
Generate attribute weights and distribution strategies:

    # Interactive or notebook execution
    llm_attribute_weighting.ipynb
Then run graph-based blocking:

    python blocking.py
#### Hierarchical Reasoning Matching + Adaptive Connector
Run matching with dynamic thresholding and feedback-based refinement:

    python matching.py
 
All experiments were run on a Linux server with Intel Xeon (2.3GHz) and 448GB RAM.