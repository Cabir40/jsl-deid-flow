# base_pipelines/

Spark NLP's cache for JSL pretrained pipelines (`config.yaml` → `spark.params.spark.jsl.settings.pretrained.cache_folder`).
The de-id pipelines named in `config.yaml` → `models.base_pipelines` (e.g. `optimized_v2` =
`clinical_deidentification_docwise_benchmark_optimized_v2`) download here with your licence the first time a stage
uses them. To skip the download on a machine without internet, copy the unzipped pipeline folder from another
machine's cache here (keep its folder name, e.g. `clinical_deidentification_..._en_6.2.2_3.4_1765...`).
