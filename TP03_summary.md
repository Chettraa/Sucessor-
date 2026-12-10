# TP-03 — Unsloth, LoRA and Fine-tuning

**Course:** Advanced Programming for Data Science (APDS), Department of Applied Mathematics and Statistics (AMS), ITC
**Lecturer:** Mr. VANN Visal
**Student:** Nang Chettra, **ID:** e20220468

> Practical part: [TP_04_LLM-fine-tuning.ipynb](TP_04_LLM-fine-tuning.ipynb) fine-tunes **Gemma 3 4B** to turn **Khmer robot commands** into structured actions. All numbers quoted below come from that run.

---

## 1. What is Unsloth?

**Unsloth** is an open-source library that makes fine-tuning of large language models faster and lighter. It sits on top of the Hugging Face stack (`transformers`, `peft`, `trl`) and supports model families such as Llama, Gemma, Mistral, Qwen and Phi.

It does not change *what* is learned. It changes *how efficiently* training runs:

| Technique | Effect |
|---|---|
| Hand-written GPU kernels (Triton) for attention, RoPE, cross-entropy, etc. | Fewer wasted operations, so faster steps |
| 4-bit loading via `bitsandbytes` (QLoRA) | Base weights take about ¼ of the fp16 memory |
| Gradient checkpointing (`"unsloth"` mode) | Recomputes activations instead of storing them, so less memory |
| Patches for chat templates and tokenizers | Fewer silent format bugs |

**Why it matters for students:** a 4-billion-parameter model would normally need a large GPU. In my run it trained on a **free Colab Tesla T4** with **6.3 GB peak memory** and finished 60 steps in **7.8 minutes**.

The speed and memory figures that Unsloth advertises ("2× faster", "up to 70 % less memory") are **benchmark results, not guarantees**. The real savings depend on the model, sequence length, batch size and GPU. Faster training also does not mean a *better* model: data quality and hyper-parameters still decide accuracy.

---

## 2. Requirements

| Requirement | Why |
|---|---|
| NVIDIA GPU with CUDA and a matching PyTorch build | The kernels are written for CUDA |
| Enough VRAM for model + activations | 4-bit Gemma 3 4B with LoRA used ≈ 6.3 GB in my run |
| Supported Python version (a clean virtual environment) | Avoids version conflicts between `torch`, `transformers` and `trl` |
| Internet and disk space | Model weights are downloaded from Hugging Face (several GB) |
| A Hugging Face token, for gated models | Some models (e.g. Llama) require accepting a licence first |

There is no single VRAM number for "Unsloth". Smaller models, shorter `max_seq_length` and 4-bit loading all lower the requirement.

### Pre-installation checklist

1. Create a fresh virtual environment, or use Colab, which already has CUDA.
2. Check the GPU driver:
   ```bash
   nvidia-smi
   ```
3. Check that PyTorch can see the GPU:
   ```python
   import torch
   print(torch.__version__, torch.cuda.is_available())
   print(torch.cuda.get_device_name(0))      # e.g. "Tesla T4"
   ```
4. Choose a model, and check its licence and whether it needs a token.
5. Prepare the dataset in one consistent format (for me: a CSV with `input` and `output` columns).

---

## 3. Installation

```bash
python -m pip install --upgrade pip
python -m pip install unsloth
```

In a notebook, use `%pip install unsloth` so that the package goes into the running kernel, then restart the kernel. On Colab I installed with `--no-deps` plus explicit dependencies (`bitsandbytes`, `peft`, `trl`, `xformers`, …) so that pip would not replace Colab's pre-installed PyTorch.

---

## 4. Loading a model and the chat template

### 4.1 Loading in 4-bit

```python
from unsloth import FastModel        # FastLanguageModel for text-only models

model, tokenizer = FastModel.from_pretrained(
    model_name="unsloth/gemma-3-4b-it",
    max_seq_length=2048,
    load_in_4bit=True,       # QLoRA: base weights stored in 4-bit
    load_in_8bit=False,
    full_finetuning=False,   # we only train adapters
)
```

Loading only prepares the model. Nothing has been trained yet.

### 4.2 Why chat templates matter

An instruction-tuned model was trained with **special tokens** that mark who is speaking and where each turn ends. Fine-tuning data **must use the exact same format**. Otherwise the model sees an input shape it was never trained on, and the results get worse.

**Llama-3 template** (the example from class):

```text
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

What is a Python list?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

A list is an ordered, mutable collection.<|eot_id|>
```

```python
from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(tokenizer, chat_template="llama-3")
```

**Gemma-3 template** (what I used, because my base model is Gemma):

```text
<bos><start_of_turn>user
ទៅមុខ១០ម<end_of_turn>
<start_of_turn>model
{'action':'move','params':{'distance':10,'is_forward':True,'unit':'meter'}}<end_of_turn>
```

```python
tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

messages = [
    {"role": "user", "content": command_kh},
    {"role": "assistant", "content": action_dict},
]
text = tokenizer.apply_chat_template(messages, tokenize=False,
                                     add_generation_prompt=False)
```

| Use | `add_generation_prompt` | Contents |
|---|---|---|
| Training | `False` | Full conversation, including the correct answer |
| Inference | `True` | Conversation up to the user turn, plus the opening tag of the model turn, so the model writes the answer |

**A pitfall I met:** Gemma's template already adds `<bos>`, and the tokenizer adds another one. When I printed a training sample I got `<bos><bos><start_of_turn>…`. A duplicated BOS token is a known issue. The fix is to remove the prefix from the formatted text (`text.removeprefix("<bos>")`) before tokenising.

---

## 5. LoRA: Low-Rank Adaptation

### 5.1 The idea

Full fine-tuning updates every weight, which is 4 billion numbers for my model, plus their optimizer states. LoRA **freezes** the original weights and learns a small **low-rank update** for selected weight matrices:

$$
W' = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A,
\qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)
$$

- $W_0$ (frozen): the pre-trained weight, $d \times k$.
- $A, B$ (trained): $r(d + k)$ parameters instead of $d \cdot k$.
- $B$ starts at zero, so at step 0 the model behaves exactly like the base model.

For example, a 2560 × 2560 weight matrix (2560 is Gemma 3 4B's hidden size) has 6.55 M weights. With $r = 8$, LoRA trains only $8 \times (2560 + 2560) = 40{,}960$ of them, **0.6 %** of that matrix.

**QLoRA** = LoRA adapters trained on top of a **4-bit quantised** frozen base model. That is what `load_in_4bit=True` + `get_peft_model` gives.

### 5.2 My configuration

```python
model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=False,      # text-only task: leave the vision encoder frozen
    finetune_language_layers=True,
    finetune_attention_modules=True,   # q, k, v, o projections
    finetune_mlp_modules=True,         # gate, up, down projections
    r=8,
    lora_alpha=8,
    lora_dropout=0,
    bias="none",
    random_state=3407,
)
```

| Parameter | My value | Meaning and reasoning |
|---|---|---|
| `r` | **8** | Rank of the update. Higher = more capacity and more parameters. The task (one fixed output schema) is narrow, so a small rank is enough and lowers the risk of overfitting. |
| `lora_alpha` | **8** | Scaling. $\alpha / r = 1$, so the update is used at its natural scale. `alpha = r` is a common starting point. |
| Target modules | attention + MLP | Adapting both the attention and the feed-forward layers works better than attention alone. |
| `finetune_vision_layers` | `False` | Gemma 3 is multimodal, but my data is text only. |
| `lora_dropout` | 0 | No adapter dropout. This is the setting Unsloth optimises for, and it is fine for short training. |
| `bias` | `"none"` | Bias terms stay frozen. |
| `random_state` | 3407 | Reproducible initialisation of $A$. |

**Result:** 14,901,248 trainable parameters out of ≈ 4.0 B, **0.37 %** of the model. The saved adapter is tens of MB instead of the ~8 GB of the full model in fp16.

| Option | What it changes |
|---|---|
| `use_rslora=True` | Scaling becomes $\alpha / \sqrt{r}$, which is more stable for large ranks |
| `loftq_config` | Initialises the adapters to compensate for quantisation error |
| `use_gradient_checkpointing="unsloth"` | Trades compute for memory, which makes longer sequences possible |

---

## 6. Fine-tuning

### 6.1 Definition

**Fine-tuning** continues the training of a pre-trained model on a smaller, task-specific dataset, so that its *behaviour* adapts. Examples are a new output format, a domain vocabulary, or a style. The model keeps its general knowledge and does not become a "smaller" model.

### 6.2 My workflow

```text
data_kh.csv (2,930 Khmer command → action pairs)
   │  apply Gemma-3 chat template
   ▼
formatted "text" column
   │  SFTTrainer + train_on_responses_only (loss only on the model's answer)
   ▼
60 steps, effective batch 8, lr 2e-4, AdamW 8-bit, linear decay
   │
   ▼
LoRA adapters saved (save_pretrained) → inference / merge to fp16 / GGUF
```

**Training only on responses.** `train_on_responses_only` sets the labels of the user part to `-100`, so the loss ignores it. The model is not graded on predicting the user's command, only on producing the right action. I checked this by decoding the labels of row 100: only the action dictionary was left.

### 6.3 Results

| | |
|---|---|
| Loss | 5.38 → ≈ 0.5 in 60 steps |
| Time / memory | 7.8 min, 6.31 GB peak (0.85 GB for training itself) on a T4 |
| `ទៅមុខ១០ម` (forward 10 m) | `{'action':'move','params':{'distance':10,'is_forward':True,'unit':'meter'}}` ✅ |
| `បន្តទៅក្រោយ៩ម` (backward 9 m) | `… 'distance':9,'is_forward':False …` ✅ |
| `ទៅមុខ១០មហើយបត់ឆ្វេង` (forward 10 m, then turn left) | one `move` + one `rotate` (90°, counter-clockwise) ✅ |

The model learned to read Khmer numerals, map direction words to boolean flags, and split compound commands, after seeing only ~480 examples.

### 6.4 Risks to watch

- **Overfitting:** too many epochs or too high a rank on a small dataset makes the model memorise. Always keep a **validation set**. My run has no held-out split yet, which is the first thing to add.
- **Data leakage:** near-duplicate commands in train and test inflate the scores. Split *by command*, not by row.
- **Catastrophic forgetting:** the model may get worse at general tasks. For a single-purpose robot parser this is acceptable.
- **Sampling:** for a controller, use greedy decoding so the same command always gives the same action.

---

## 7. Fine-tuning vs RAG

**RAG (Retrieval-Augmented Generation)** keeps the model unchanged and, at question time, **retrieves** relevant documents (usually by embedding similarity) and puts them into the prompt.

| | Fine-tuning | RAG |
|---|---|---|
| What changes | Model (adapter) weights | Only the prompt; weights stay frozen |
| Best for | **Behaviour**: output format, style, a narrow skill | **Knowledge**: facts from documents that change |
| Updating | Retrain | Re-index the documents |
| Cost at inference | None extra | Retrieval + a longer prompt |
| Traceability | Hard to see *why* it answered | Can cite the retrieved source |
| Main failure | Overfitting; confident wrong facts | Retrieves the wrong passage, or ignores it |

**For my robot task, fine-tuning is the right choice.** There are no documents to look up. The model has to learn a *mapping* (Khmer text → fixed schema), which is a behaviour. RAG would suit a different robot feature, such as answering "how do I charge the robot?" from a manual. The two can also be combined: fine-tune the output format and retrieve the facts.

---

## 8. Conclusion

- **Unsloth** makes LoRA/QLoRA training of a 4B model possible on a free T4 GPU by combining 4-bit loading, optimised kernels and gradient checkpointing.
- **Chat templates** must match the base model exactly. Mistakes such as a duplicated `<bos>` are easy to make and hard to notice.
- **LoRA** trains a low-rank update ($\frac{\alpha}{r}BA$) instead of the full weights. In my run that was 0.37 % of the parameters, and it was enough to learn a new structured-output task in Khmer.
- **Fine-tuning** teaches behaviour; **RAG** supplies knowledge. The choice depends on what the model is missing.
