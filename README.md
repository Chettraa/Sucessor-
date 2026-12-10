# Advanced Programming for Data Science (APDS)

**Student:** Nang Chettra, **ID:** e20220468
Department of Applied Mathematics and Statistics (AMS), Institute of Technology of Cambodia (ITC)

| Assignment | Files |
|---|---|
| TP-01: Python foundations, clean code, PEP 8 | [TP_01.md](TP_01.md) |
| TP-02: OOP and design patterns (Strategy, Decorator, Factory, Template Method) | [TP_02.ipynb](TP_02.ipynb) (writes `robot_sensor_log*.csv`) |
| TP-03: Unsloth, LoRA and fine-tuning (summary) | [TP03_summary.md](TP03_summary.md) |
| TP-04: Fine-tuning practice | [TP_04_LLM-fine-tuning.ipynb](TP_04_LLM-fine-tuning.ipynb), [TP_04_Spark_TTS_(0_5B).ipynb](TP_04_Spark_TTS_(0_5B).ipynb) |
| Evaluation methods for LLMs | [summary_of_evaluation_methods_for_llm.md](summary_of_evaluation_methods_for_llm.md), [code/Implementation_code.ipynb](code/Implementation_code.ipynb) |

**Common theme:** all assignments use one project: a Gemma 3 model fine-tuned to turn **Khmer robot commands** into structured actions.

## Running

- TP-02 and the evaluation notebook run on CPU (`pandas`, `scikit-learn`). The evaluation notebook also cross-checks against `sacrebleu`, `rouge-score` and `jiwer` if they are installed.
- The fine-tuning notebook needs a CUDA GPU (it was run on a Google Colab T4) and the dataset `data_kh.csv`.
