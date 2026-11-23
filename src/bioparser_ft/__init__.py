"""The trait extraction of BioParser: ETS records from a scientific article about mammals.

Two pipelines:

* the block model (the main one, the higher scores)::

      PDF --MinerU--> markdown --blocks--> one prompt for each block --Qwen3.5 + LoRA--> records
          --postprocess.block_outputs_to_ets_records--> ETS JSON

  More runs (seeds, models) give a better result together: ensemble.vote_values keeps the values
  that more runs give.
* the table pipeline::

      PDF --MinerU--> structured_content.json --document--> tables (grids of cells)
          --Qwen3.5 + LoRA (maptask)--> one JSON mapping for each table --tables.expand--> records
          --postprocess.ets_dataset--> ETS JSON

The modules (the stdlib-only modules can go into the FastAPI service without the GPU stack):

* ``blocks``      - the blocks of an article and their prompts                      (stdlib only)
* ``build_dataset`` - the dataset of the block model (``augment``: simulated examples) (stdlib only)
* ``rowformat``   - the output format of the block model (keyed, JSON, TSV)          (stdlib only)
* ``ensemble``    - the vote over the records of more runs                           (stdlib only)
* ``document``    - the parsed PDF: blocks, sections and tables as grids of cells   (stdlib only)
* ``tables``      - the table mapping, the cell templates and the expander           (stdlib only)
* ``maptask``     - the prompt and the parser of the mapping task, the derived fields (stdlib only)
* ``schema``      - the columns of the delivered files and of the ETS form, the prompts (stdlib only)
* ``postprocess`` - the taxon rank, the ETS form and the 20 delivered columns          (stdlib only)
* ``tsv``         - the reader and the writer of the client ETS TSV files              (stdlib only)
* ``pairing``, ``linking`` - the pairs of TSV files and parsed PDF files               (stdlib only)
* ``evidence``    - the evidence of each label row: table cells or a sentence          (stdlib only)
* ``induce``      - the silver mappings from the label rows                            (stdlib only)
* ``mapdata``     - the dataset of the mapping task                                    (stdlib only)
* ``gold``        - the gold set                                                       (stdlib only)
* ``evaluate``, ``analysis`` - the scores and the bootstrap intervals                  (stdlib only)
* ``chat``        - the chat text of the training and the inference (needs a tokenizer)
* ``train``, ``infer``, ``maprun`` - the training, the generation and the model runs (GPU stack)
* ``grpo``        - GRPO after the training, with rewards from the records          (GPU stack)
* ``distributed`` - one training process for each GPU (torchrun)
* ``fetch``       - get the PDF files of the articles
"""

__version__ = "0.4.0"
