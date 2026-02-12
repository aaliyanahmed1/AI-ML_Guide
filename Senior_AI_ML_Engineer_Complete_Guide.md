# Senior AI/ML Engineer - Complete Interview Preparation Guide

**Position:** Senior AI/ML Engineer  
**Key Areas:** LLM Fine-tuning | Model Evaluation | Deep Learning | Vector Databases | FastAPI | Communication

---

## 📚 Table of Contents

1. [LLM Fine-tuning](#1-llm-fine-tuning)
2. [Model Evaluation & Benchmarking](#2-model-evaluation--benchmarking)
3. [Deep Learning (PyTorch/TensorFlow)](#3-deep-learning)
4. [Vector Databases](#4-vector-databases)
5. [FastAPI](#5-fastapi)
6. [Communication Skills](#6-communication-skills)
7. [System Design](#7-system-design)
8. [Behavioral Questions](#8-behavioral-questions)

---

## 1. LLM Fine-tuning

### Core Concepts

**What is Fine-tuning?**
Fine-tuning adapts a pre-trained model to a specific task using a smaller, task-specific dataset.

### Types of Fine-tuning

#### 1. Full Fine-tuning
- Updates ALL model parameters
- Requires significant compute
- Risk: Catastrophic forgetting
- **Use when:** Large dataset, critical performance, abundant resources

#### 2. LoRA (Low-Rank Adaptation)
**Best for production** ⭐

Key advantages:
- 99% reduction in trainable parameters
- 10-50x faster training
- Easy to swap adapters
- No inference latency increase

**Key Parameters:**
- `r` (rank): 8-16 typically (lower = fewer params)
- `lora_alpha`: 16-32 (scaling factor)
- `target_modules`: ["q_proj", "v_proj"] minimum

#### 3. QLoRA (Quantized LoRA)
- 4-bit quantization + LoRA
- Fine-tune 65B models on 48GB GPU
- 75% memory reduction
- 98-99% accuracy maintained

#### 4. Other PEFT Methods
- **Prefix Tuning:** Learn task-specific prefix vectors
- **Prompt Tuning:** Optimize soft prompts
- **Adapter Layers:** Small bottleneck layers
- **IA3:** Scale activations efficiently

### Best Practices

#### Data Preparation
✅ Clean and deduplicate
✅ Format consistently (instruction/input/output)
✅ 80/10/10 split
✅ Balance classes

#### Training Configuration
```
Learning Rate: 2e-4 (LoRA), 1e-5 (full)
Epochs: 3-5 (avoid overfitting)
Batch Size: As large as possible
Gradient Accumulation: Simulate larger batches
Warmup: 100-500 steps
Scheduler: Cosine annealing
```

#### Preventing Overfitting
1. Early stopping on validation loss
2. Dropout (0.05-0.1)
3. Data augmentation
4. Mix 10-20% general domain data
5. Weight decay (0.01)
6. Gradient clipping (max_norm=1.0)

### Common Challenges

**Problem:** Catastrophic Forgetting
**Solution:** Mix original pre-training data, use EWC

**Problem:** OOM Errors
**Solution:** 
- Gradient checkpointing
- Reduce batch size + gradient accumulation
- Use quantization (4-bit/8-bit)
- DeepSpeed ZeRO

**Problem:** Slow Training
**Solution:**
- Mixed precision (fp16/bf16)
- Flash Attention
- Compile models (torch.compile)
- Optimize data loading

---

### Interview Questions - LLM Fine-tuning

**Q1: What's the difference between fine-tuning and pre-training?**

**Answer:** Pre-training trains a model from scratch on massive corpus using unsupervised learning (e.g., next token prediction), requiring months and millions of dollars. Fine-tuning adapts a pre-trained model to specific tasks with supervised learning on smaller datasets, taking hours to days and costing hundreds to thousands of dollars.

---

**Q2: When would you use LoRA vs full fine-tuning?**

**Answer:**

**Use LoRA when:**
- Limited compute resources
- Need quick iterations
- Multiple task adapters needed
- Small-medium datasets (< 100K)

**Use Full Fine-tuning when:**
- Large, high-quality dataset available
- Maximum performance critical
- Abundant computational resources
- Domain very different from pre-training

---

**Q3: Explain the rank parameter in LoRA**

**Answer:** The rank (r) determines dimensionality of low-rank update matrices. Lower rank = fewer parameters (faster, less memory) but less expressive. Higher rank = more capacity but higher cost. Typical values: 4-64, with 8-16 being optimal for most tasks. Research shows even r=8 achieves 95%+ of full fine-tuning performance.

---

**Q4: How do you prevent overfitting when fine-tuning?**

**Answer:** Key strategies:
1. Monitor validation loss with early stopping
2. Use dropout (0.05-0.1) on LoRA layers
3. Data augmentation (paraphrasing, back-translation)
4. Mix in general domain data (10-20%)
5. Lower learning rate and fewer epochs
6. Weight decay for regularization
7. Gradient clipping for stability

---

**Q5: What is gradient accumulation?**

**Answer:** Gradient accumulation accumulates gradients over multiple forward/backward passes before updating weights, simulating larger batch sizes without requiring more GPU memory. Use when GPU memory is limited but you need large effective batches for stability. Example: batch_size=4 with accumulation_steps=4 = effective batch of 16.

---

## 2. Model Evaluation & Benchmarking

### Evaluation Metrics

#### For Text Generation

**1. Perplexity**
- Measures how well model predicts samples
- **Lower = better** (less "surprised")
- Range: 1 to ∞ (1 = perfect)
- Good for: Comparing language models
- Limitation: Doesn't measure semantic quality

**2. BLEU (0-100)**
- N-gram overlap with references
- Higher = better
- Good for: Translation, summarization
- **Limitations:**
  - Doesn't capture semantics
  - Requires exact matches
  - Needs multiple references

**3. ROUGE (0-1)**
- **ROUGE-1:** Unigram overlap
- **ROUGE-2:** Bigram overlap
- **ROUGE-L:** Longest common subsequence
- Best for: Summarization tasks

**4. BERTScore**
- Uses contextual embeddings
- Semantic similarity (not just surface)
- More robust than BLEU/ROUGE
- Correlates better with human judgment

**5. Human Evaluation**
- Fluency: Grammatical and natural?
- Coherence: Logical sense?
- Relevance: Addresses prompt?
- Factuality: Accurate information?

#### For Classification

- **Accuracy:** Correct predictions / Total
- **Precision:** True Positives / (TP + FP)
- **Recall:** True Positives / (TP + FN)
- **F1-Score:** Harmonic mean of P & R
- **Confusion Matrix:** Detailed error analysis

#### For Retrieval/RAG

- **Precision@K:** Relevant docs in top K
- **Recall@K:** Fraction of relevant docs retrieved
- **MRR:** Mean Reciprocal Rank
- **NDCG@K:** Normalized Discounted Cumulative Gain

### Standard Benchmarks

#### General Language Understanding
- **MMLU:** 57 tasks (STEM, humanities, social sciences)
- **HellaSwag:** Common sense reasoning
- **TruthfulQA:** Truthfulness and factuality
- **BBH:** 23 challenging reasoning tasks
- **ARC:** Science question answering

#### Code & Math
- **HumanEval:** 164 Python problems
- **MBPP:** 974 Python tasks
- **GSM8K:** 8,500 grade school math
- **MATH:** 12,500 competition math

#### Domain-Specific
- **Medical:** MedQA, PubMedQA
- **Legal:** LegalBench
- **Multimodal:** MMMU

---

### Interview Questions - Evaluation

**Q1: What metrics would you use for a summarization model?**

**Answer:**
- **ROUGE scores:** N-gram overlap (ROUGE-1, ROUGE-2, ROUGE-L)
- **BERTScore:** Semantic similarity
- **Human evaluation:** Coherence, factuality, relevance
- **Task-specific:** Compression ratio, information retention

---

**Q2: Intrinsic vs Extrinsic evaluation?**

**Answer:** 
- **Intrinsic:** Measures model quality directly (perplexity, accuracy, F1)
- **Extrinsic:** Measures performance on downstream/real-world tasks
- Example: Intrinsic = text encoder classification accuracy; Extrinsic = how well it improves recommendations

---

**Q3: How to detect overfitting?**

**Answer:**
1. Large gap between train/validation metrics
2. Training loss decreases while validation plateaus/increases
3. Poor performance on out-of-distribution data
4. Model memorization (verbatim outputs)
5. High variance in k-fold cross-validation

---

**Q4: How to A/B test two LLMs?**

**Answer:**
1. Define evaluation criteria (accuracy, speed, cost)
2. Use standard benchmarks + domain-specific tests
3. Statistical significance testing (paired t-test)
4. Consider production metrics (latency, user satisfaction)
5. Run on same test set with same conditions

---

## 3. Deep Learning (PyTorch/TensorFlow)

### PyTorch Fundamentals

#### Key Concepts
- **Tensors:** Multi-dimensional arrays with GPU acceleration
- **Autograd:** Automatic differentiation
- **nn.Module:** Base class for neural networks
- **DataLoader:** Efficient data loading
- **Optimizers:** SGD, Adam, AdamW

#### Training Loop Steps
1. `optimizer.zero_grad()` - Zero gradients
2. `output = model(input)` - Forward pass
3. `loss = criterion(output, target)` - Compute loss
4. `loss.backward()` - Backward pass
5. `optimizer.step()` - Update weights

#### Important Operations
```python
# Device management
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Gradient control
with torch.no_grad():  # Disable gradients
    prediction = model(x)

# Training/Eval modes
model.train()  # Enable dropout, batch norm training
model.eval()   # Disable dropout, use learned stats

# Save/Load
torch.save(model.state_dict(), 'model.pth')
model.load_state_dict(torch.load('model.pth'))
```

### Optimization Techniques

#### Optimizers
- **SGD:** Simple, needs momentum (0.9)
- **Adam:** Adaptive learning, good default
- **AdamW:** Adam with decoupled weight decay ⭐

#### Learning Rate Schedulers
- **StepLR:** Decay every N epochs
- **CosineAnnealing:** Smooth decrease
- **ReduceLROnPlateau:** Reduce when metric plateaus
- **Warmup + Decay:** Start low, ramp up, then decrease

#### Mixed Precision Training
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():  # FP16 forward pass
    output = model(input)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```
**Benefits:** 2-3x faster, 50% less memory

#### Gradient Accumulation
```python
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = loss / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

---

### Interview Questions - Deep Learning

**Q1: Difference between `model.train()` and `model.eval()`?**

**Answer:**
- **train():** Enables training mode - dropout active, batchnorm updates running stats
- **eval():** Inference mode - dropout off, batchnorm uses learned stats
- **Critical** to switch modes appropriately!

---

**Q2: Why `optimizer.zero_grad()`?**

**Answer:** PyTorch accumulates gradients by default. Must zero them before each backward pass, otherwise gradients from previous batches add up, causing incorrect updates.

---

**Q3: How does mixed precision training work?**

**Answer:** Uses FP16 for forward/backward passes (faster, less memory) while keeping FP32 master copy of weights for accuracy. Uses loss scaling to prevent gradient underflow. Can train 2-3x faster with similar accuracy.

---

**Q4: What is gradient clipping?**

**Answer:** Limits maximum gradient magnitude to prevent exploding gradients, especially in RNNs/Transformers. Typical value: max_norm=1.0. Implemented as:
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

**Q5: Debugging NaN losses?**

**Answer:**
1. Check for division by zero
2. Check learning rate (too high?)
3. Enable `torch.autograd.set_detect_anomaly(True)`
4. Check for NaN in input data
5. Apply gradient clipping
6. Use mixed precision with proper scaling

---

## 4. Vector Databases

### What Are Vector Databases?

Specialized storage optimized for:
- Storing high-dimensional embeddings
- Fast similarity search (ANN algorithms)
- Semantic retrieval
- Essential for RAG systems

### Similarity Metrics

1. **Cosine Similarity** (-1 to 1)
   - Best for: Text embeddings
   - 1 = identical, 0 = orthogonal, -1 = opposite

2. **Euclidean Distance** (0 to ∞)
   - Best for: When magnitude matters
   - 0 = identical, larger = more different

3. **Dot Product**
   - Faster than cosine if vectors normalized
   - Works well for most use cases

### Popular Vector Databases

#### Pinecone
✅ Fully managed, cloud-hosted  
✅ Scales to billions of vectors  
✅ Namespace support  
✅ Metadata filtering  
❌ Paid service  
**Best for:** Production apps, easy setup

#### Weaviate
✅ Self-hosted or cloud  
✅ Built-in RAG  
✅ Hybrid search (BM25 + vector)  
✅ GraphQL API  
**Best for:** RAG applications

#### Milvus
✅ Open source, highly scalable  
✅ Multiple index types (HNSW, IVF)  
✅ GPU acceleration  
❌ Complex setup  
**Best for:** Large-scale deployments

#### Chroma
✅ Embedded or client-server  
✅ Python-first, easy to use  
✅ Auto-embedding  
**Best for:** Prototyping, local dev

### RAG Implementation

```
1. Document Ingestion → Parse, chunk, embed
2. Store in Vector DB → Index embeddings
3. Query → User question → Embed query
4. Retrieve → Similarity search → Top K docs
5. Rerank → Cross-encoder → Best docs
6. Generate → LLM with context → Answer
```

---

### Interview Questions - Vector Databases

**Q1: Vector DB vs Traditional DB?**

**Answer:**
- **Traditional:** Exact match, SQL queries, structured data
- **Vector:** Similarity search, semantic queries, high-dimensional data
- Vector DBs use ANN (Approximate Nearest Neighbor) algorithms for speed

---

**Q2: ANN algorithms?**

**Answer:**
- **HNSW:** Hierarchical navigable small world graphs - fast, accurate
- **IVF:** Inverted file index with clustering - good for large scale
- **Trade-off:** Speed vs accuracy (approximate but 100-1000x faster than exact search)

---

**Q3: Cosine vs Euclidean distance?**

**Answer:**
- **Cosine:** When direction matters, not magnitude (text embeddings)
- **Euclidean:** When absolute distance matters (image features)
- Cosine normalized [-1, 1], Euclidean unbounded

---

**Q4: Hybrid search?**

**Answer:** Combines vector search (semantic) with keyword search (BM25). Alpha parameter controls balance (0=pure keyword, 1=pure vector, 0.5=balanced). Better for queries needing both exact matches and semantic similarity.

---

## 5. FastAPI

### Why FastAPI?

✅ High performance (comparable to Node.js)  
✅ Automatic API documentation (Swagger)  
✅ Type validation with Pydantic  
✅ Native async support  
✅ Dependency injection  
✅ Easy to learn

### Key Features for ML APIs

**1. Request/Response Validation**
```python
from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
```

**2. Dependency Injection**
```python
def get_model():
    return load_model()

@app.post("/predict")
async def predict(
    request: PredictionRequest,
    model = Depends(get_model)
):
    return model.predict(request.text)
```

**3. Background Tasks**
```python
@app.post("/process")
async def process(
    file: bytes,
    background_tasks: BackgroundTasks
):
    background_tasks.add_task(process_file, file)
    return {"status": "processing"}
```

**4. Async Support**
```python
@app.get("/data")
async def get_data():
    results = await asyncio.gather(
        fetch_from_db(),
        fetch_from_api()
    )
    return results
```

### Production Deployment

```bash
# Development
uvicorn main:app --reload

# Production with Gunicorn + Uvicorn workers
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker
```

**Key Configuration:**
- Workers = (CPU cores × 2) + 1
- Use reverse proxy (Nginx)
- Enable CORS middleware
- Add compression (GZip)
- Implement rate limiting
- Use authentication (JWT)

---

### Interview Questions - FastAPI

**Q1: FastAPI vs Flask?**

**Answer:**
- **FastAPI:** Async support, faster, auto docs, type validation, modern
- **Flask:** Synchronous, mature ecosystem, simpler for basic apps
- FastAPI better for: ML APIs, high concurrency, modern projects

---

**Q2: Dependency injection in FastAPI?**

**Answer:** Reusable components injected into route handlers. Useful for DB connections, auth, shared services. Supports async/sync functions. Can have nested dependencies. Executes dependencies before route handler.

---

**Q3: `async def` vs `def` in FastAPI?**

**Answer:**
- **async def:** For I/O-bound ops (DB queries, API calls) - runs in event loop
- **def:** For CPU-bound ops (ML inference) - runs in threadpool
- FastAPI auto-handles both correctly

---

**Q4: Rate limiting implementation?**

**Answer:**
1. Use middleware or dependency
2. Track requests by IP/user in Redis
3. Increment counter with expiry
4. Return 429 status when exceeded
5. Include headers (X-RateLimit-Remaining)

---

## 6. Communication Skills

### Technical Communication

#### SCQA Framework
- **Situation:** Current state
- **Complication:** The problem
- **Question:** What needs solving
- **Answer:** Your solution

Example:
```
S: Current model takes 5 seconds/response
C: Users expect < 1 second
Q: How to reduce latency?
A: Use quantization → 75% size reduction → 0.8s latency
```

#### Explaining Complex Concepts

❌ **Bad:** "Transformers use self-attention mechanisms with multi-head attention..."

✅ **Good:** "Think of transformers like an efficient reader. Instead of reading word-by-word, it looks at all words at once and understands how they relate, making it faster and better at understanding context."

### Behavioral Interviews

#### STAR Method
- **Situation:** Set context
- **Task:** Your responsibility
- **Action:** What you did (be specific!)
- **Result:** Outcome with metrics

Example:
```
S: Model performing poorly on edge cases
T: Improve edge case handling without retraining
A: Analyzed failure patterns, created synthetic edge cases,
   implemented ensemble with rule-based fallback
R: Edge case accuracy: 45% → 82%, no production retrain
```

### Common Behavioral Questions

1. **Tell me about a challenging ML project**
2. **Describe when your model underperformed in production**
3. **How do you handle disagreements?**
4. **Time you learned new technology quickly**
5. **Project that didn't go as planned**

**Prepare 2-3 STAR stories covering:**
- Technical challenge overcome
- Collaboration/conflict resolution
- Learning/adaptation
- Failure/lesson learned

---

## 7. System Design

### LLM Inference System

**Architecture:**
```
Load Balancer
    ↓
API Layer (FastAPI)
    ↓
Model Server (vLLM/TensorRT-LLM)
    ↓
Cache (Redis)
    ↓
Queue (Celery)
    ↓
Monitoring (Prometheus)
```

**Key Components:**
1. **Load Balancer:** Distribute requests (Nginx, ALB)
2. **API:** Request validation, auth, rate limiting
3. **Model Server:** Efficient batching, KV-cache optimization
4. **Cache:** Store frequent query results (Redis)
5. **Queue:** Async processing for non-urgent requests
6. **Monitoring:** Track latency, throughput, errors

**Optimizations:**
- Model quantization (INT8/INT4)
- Request batching
- KV-cache reuse
- Speculative decoding
- Multi-GPU deployment

### RAG System Design

**Pipeline:**
```
1. Ingestion: Document → Chunks → Embeddings → Vector DB
2. Retrieval: Query → Embedding → Similarity Search
3. Reranking: Cross-encoder → Top results
4. Generation: LLM + Context → Answer
```

**Key Decisions:**
- Chunk size: 256-512 tokens typically
- Overlap: 20-50 tokens
- Top-K: 5-20 docs retrieved
- Rerank: Top 3-5 after cross-encoder

---

## 8. Behavioral Questions - Detailed Answers

### Q: "Tell me about a challenging ML project"

**Example Answer (STAR):**

**Situation:** At [Company], we had a text classification model with 78% accuracy, but it struggled with ambiguous categories and new product types.

**Task:** I was tasked with improving accuracy to 90%+ while maintaining < 100ms latency, and handling new categories without full retraining.

**Action:**
- Analyzed failure modes: 60% errors on category boundaries
- Implemented hierarchical classification (coarse → fine-grained)
- Fine-tuned with LoRA (r=16) on confusion pairs
- Added confidence-based routing to human review
- Created continuous learning pipeline with weekly adapter updates

**Result:**
- Accuracy: 78% → 92% (+14 percentage points)
- Latency: Maintained 85ms average
- Reduced human review by 40%
- Deployed to 1M+ daily requests
- Published internal case study

---

### Q: "Describe a time when your model underperformed in production"

**Example Answer:**

**Situation:** Deployed sentiment analysis model that worked well in testing (85% accuracy) but dropped to 65% in production after 2 weeks.

**Task:** Investigate root cause and fix without service interruption.

**Action:**
- Monitored live traffic, detected input distribution shift
- Users sending domain-specific jargon not in training data
- Set up A/B test with original + retrained model
- Collected production data, curated 5K labeled examples
- Fine-tuned with domain adaptation on new data
- Implemented online monitoring for future drift

**Result:**
- Production accuracy recovered to 83%
- Added drift detection alerts (trigger at >5% drop)
- Created automated retraining pipeline (monthly)
- Shared learnings in team post-mortem

**Lesson:** Always monitor production distributions, not just accuracy. Build drift detection from day one.

---

### Q: "How do you handle disagreements with team members?"

**Example Answer:**

**Situation:** Disagreed with teammate about model architecture. They wanted transformer, I suggested CNN for speed.

**Task:** Reach decision that serves project goals.

**Action:**
- Proposed experiment: Implement both approaches
- Defined success metrics: accuracy, latency, model size
- Ran benchmarks over weekend
- Presented data objectively: Transformer 2% better accuracy, CNN 5x faster
- Discussed trade-offs based on product requirements
- Team decided on CNN for MVP, transformer for v2

**Result:**
- Launched on time with CNN
- Built mutual respect through data-driven approach
- Later implemented transformer when latency was optimized
- Established pattern for future technical decisions

---

## Final Checklist

### Before Interview
- [ ] Review past projects (prepare to discuss)
- [ ] Prepare 3 STAR stories
- [ ] Practice coding examples (fine-tuning, evaluation)
- [ ] Research company's AI/ML products
- [ ] Prepare questions for interviewer

### During Interview
- [ ] Ask clarifying questions
- [ ] Think out loud
- [ ] Discuss trade-offs
- [ ] Use concrete examples
- [ ] Be honest about knowledge gaps

### Key Topics to Master
- [ ] LoRA/QLoRA parameters and use cases
- [ ] Evaluation metrics for different tasks
- [ ] PyTorch training loop
- [ ] Vector DB comparison and selection
- [ ] FastAPI async patterns
- [ ] RAG system design
- [ ] System design patterns

---

## Quick Reference

### LoRA Hyperparameters
```
r = 8-16 (rank)
lora_alpha = 16-32
target_modules = ["q_proj", "v_proj"]
learning_rate = 2e-4
epochs = 3-5
dropout = 0.05-0.1
```

### Common Metrics
```
Classification: Accuracy, Precision, Recall, F1
Generation: BLEU, ROUGE, BERTScore, Perplexity
Retrieval: Precision@K, Recall@K, NDCG, MRR
```

### Production Best Practices
```
✅ Monitor metrics continuously
✅ A/B test changes
✅ Implement circuit breakers
✅ Cache frequent queries
✅ Batch requests
✅ Set up alerts
✅ Version models
✅ Track lineage
```

---

## Good Luck! 🚀

**Remember:**
- Show your thought process
- Discuss trade-offs
- Be yourself
- Ask clarifying questions
- Use examples from experience

**Most Important:** Demonstrate that you can:
1. Solve real problems
2. Make pragmatic engineering decisions
3. Communicate effectively
4. Learn and adapt quickly

---

*End of Guide*
