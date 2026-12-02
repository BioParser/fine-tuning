"""Trait extraction for BioParser: ETS records with PDF evidence from scientific articles about mammals.

Main pipeline (block model)::

    PDF --MinerU--> markdown --blocks--> one prompt per block --Qwen3.5 + LoRA (vLLM)--> block records
        --ensemble.article_items (voting, evidence linking, article names, context)--> ETS JSON

The stdlib-only modules can be reused in the FastAPI service without the GPU training stack:

* ``blocks``, ``tableform`` - article splitting, document headers, glossaries, HTML table views (stdlib)
* ``build_dataset``, ``augment``, ``ets_targets`` - block dataset builder and augmentation      (stdlib)
* ``rowformat``, ``schema`` - model I/O format, column definitions, and system prompts          (stdlib)
* ``document``, ``tables``, ``maptask``, ``induce`` - MinerU grids, evidence expansion, names   (stdlib)
* ``evidence``, ``traitnames``, ``taxonnames``, ``contextfields``, ``validate`` - ETS postproc  (stdlib)
* ``ensemble``, ``selection``, ``postprocess``, ``tsv`` - voting and ETS JSON/TSV serialization (stdlib)
* ``pairing``, ``linking``, ``coverage``, ``markdown``, ``abbreviations``, ``symbol_fonts``     (stdlib)
* ``gold``, ``evaluate``, ``analysis``, ``verifier_reward``, ``rft`` - scoring and RFT builder  (stdlib)
* ``vllm_client`` - HTTP client for vLLM inference and runtime LoRA loading                     (stdlib)
* ``chat``, ``train``, ``losses``, ``decision``, ``soup``, ``infer``, ``maprun``, ``distributed`` (GPU)
* ``fetch`` - article PDF downloader and linker
"""

__version__ = "0.4.0"
