# Senior AI/ML Engineer - Complete Interview Preparation Guide

**Position:** Senior AI/ML Engineer  
**Key Areas:** LLM Fine-tuning | Model Evaluation | Deep Learning | Computer Vision | Vector Databases | FastAPI | Communication

---

## 📚 Table of Contents

1. [LLM Fine-tuning](#1-llm-fine-tuning)
2. [Model Evaluation & Benchmarking](#2-model-evaluation--benchmarking)
3. [Deep Learning (PyTorch/TensorFlow)](#3-deep-learning)
4. [Computer Vision & CNNs](#4-computer-vision--cnns)
5. [Vision Transformers (ViTs)](#5-vision-transformers-vits)
6. [Model Optimization & Inference](#6-model-optimization--inference)
7. [Vector Databases](#7-vector-databases)
8. [FastAPI](#8-fastapi)
9. [Communication Skills](#9-communication-skills)
10. [System Design](#10-system-design)
11. [Behavioral Questions](#11-behavioral-questions)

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

#### Basic Training Loop
```python
model = MyModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    for batch in dataloader:
        # Forward pass
        outputs = model(batch['input'])
        loss = criterion(outputs, batch['target'])
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Common Optimizers

**SGD (Stochastic Gradient Descent)**
- Simple, momentum optional
- lr: 0.01-0.1 typically
- Use when: Simple tasks, well-understood

**Adam/AdamW** ⭐
- Adaptive learning rates
- lr: 1e-4 to 1e-3 typically
- AdamW: Better weight decay handling
- Use when: Default choice for deep learning

**Learning Rate Schedulers**
- Step decay: Reduce by factor every N epochs
- Cosine annealing: Smooth decay
- OneCycleLR: Cyclical with warmup
- ReduceLROnPlateau: Reduce when plateaus

### Common Techniques

#### Batch Normalization
```python
nn.BatchNorm2d(num_features)
# Normalizes activations
# Placed after conv, before activation
```

#### Dropout
```python
nn.Dropout(p=0.5)
# Randomly zeros neurons
# Prevents overfitting
```

#### Data Augmentation
```python
from torchvision import transforms

transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
])
```

---

### Interview Questions - Deep Learning

**Q1: Explain backpropagation**

**Answer:** Backpropagation computes gradients of loss with respect to model parameters using chain rule. Starts at output layer, propagates gradients backward through network. Each layer computes gradients of its inputs and parameters. Used by optimizers to update weights.

---

**Q2: Adam vs SGD?**

**Answer:**

**SGD:**
- Updates: θ = θ - lr × ∇L
- Simple, momentum optional
- Needs careful LR tuning
- Can escape sharp minima better

**Adam:**
- Adaptive learning rates per parameter
- Momentum + RMSprop
- Less sensitive to LR choice
- Default for most deep learning

**When to use SGD:** Computer vision (with momentum), when you have time to tune LR
**When to use Adam:** NLP, default choice, rapid prototyping

---

**Q3: What is mixed precision training?**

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

## 4. Computer Vision & CNNs

### Computer Vision Fundamentals

#### Core Tasks

**1. Image Classification**
- Assign one label to entire image
- Applications: Medical diagnosis, content moderation, quality control
- Example architectures: ResNet, EfficientNet, ConvNeXt

**2. Object Detection**
- Localize and classify multiple objects
- Output: Bounding boxes + class labels
- Architectures: YOLO, Faster R-CNN, DETR

**3. Semantic Segmentation**
- Classify each pixel (no instance distinction)
- Applications: Medical imaging, autonomous driving
- Architectures: U-Net, DeepLab, SegFormer

**4. Instance Segmentation**
- Classify pixels AND distinguish instances
- Combines detection + segmentation
- Architectures: Mask R-CNN, YOLACT, SOLOv2

**5. Other Tasks**
- **Keypoint Detection:** Pose estimation, facial landmarks
- **Image Generation:** GANs, Diffusion models
- **Image-to-Image:** Style transfer, super-resolution
- **Video Understanding:** Action recognition, tracking

---

### Convolutional Neural Networks (CNNs)

#### CNN Architecture Components

**1. Convolutional Layers**
```
Purpose: Feature extraction via learned filters
Key Parameters:
- Kernel size: 3×3 most common (5×5, 7×7 for large receptive fields)
- Stride: 1 (preserve resolution) or 2 (downsample)
- Padding: 'same' (preserve size) or 'valid' (no padding)
- Channels: Number of filters (32, 64, 128, 256...)

Output size = (Input - Kernel + 2×Padding) / Stride + 1
```

**2. Pooling Layers**
```
Max Pooling: Take maximum value in window (preserves strong features)
Average Pooling: Take average (smoother downsampling)
Typical: 2×2 kernel, stride 2 (reduce by 50%)
Purpose: Spatial dimension reduction, translation invariance
```

**3. Activation Functions**
- **ReLU:** `max(0, x)` - Most common, no vanishing gradient
- **Leaky ReLU:** `max(0.01x, x)` - Prevents dying neurons
- **GELU:** `x * Φ(x)` - Used in modern architectures
- **Swish/SiLU:** `x * sigmoid(x)` - Smoother than ReLU

**4. Normalization**
- **Batch Norm:** Normalize across batch dimension
  - Reduces internal covariate shift
  - Acts as regularization
  - Place after conv, before activation
  
- **Layer Norm:** Normalize across feature dimension
  - Better for small batches
  - Used in Vision Transformers
  
- **Group Norm:** Middle ground between Batch and Layer
  - Better for small batch sizes

**5. Residual Connections (Skip Connections)**
```
Output = F(x) + x  (where F is the layer function)

Benefits:
- Solves vanishing gradient problem
- Enables very deep networks (100+ layers)
- Easier optimization
- Used in: ResNet, DenseNet, U-Net
```

---

### Famous CNN Architectures

#### 1. **LeNet-5 (1998)**
- First successful CNN
- 7 layers, 60K parameters
- MNIST digit recognition
- Historical importance

#### 2. **AlexNet (2012)**
- Breakthrough in ImageNet
- 8 layers, 60M parameters
- ReLU activation
- Dropout regularization
- Data augmentation

#### 3. **VGG (2014)**
```
Key Innovation: Depth with small filters
- Only 3×3 convolutions
- VGG-16: 16 layers, 138M params
- VGG-19: 19 layers, 144M params
- Very uniform architecture
- High memory consumption
```

#### 4. **ResNet (2015)** ⭐
```
Key Innovation: Residual connections
- ResNet-18, 34, 50, 101, 152
- Solves degradation problem
- Identity shortcuts
- Bottleneck blocks (1×1 → 3×3 → 1×1)

ResNet-50: 25M params
Most popular: ResNet-50, ResNet-101
```

#### 5. **Inception/GoogLeNet (2014)**
```
Key Innovation: Multi-scale feature extraction
- Inception modules (1×1, 3×3, 5×5 parallel)
- 1×1 convs for dimensionality reduction
- Efficient: 6.8M params (vs VGG 138M)
- Auxiliary classifiers for training
```

#### 6. **MobileNet (2017)**
```
Key Innovation: Depthwise separable convolutions
- Depthwise: 3×3 conv per channel
- Pointwise: 1×1 conv to combine
- 8-10x fewer parameters
- Mobile/edge deployment
- Latency: 22ms on mobile CPU
```

#### 7. **EfficientNet (2019)** ⭐
```
Key Innovation: Compound scaling
- Scale depth, width, resolution together
- EfficientNet-B0 to B7
- State-of-the-art accuracy/efficiency
- AutoML architecture search

EfficientNet-B0: 5.3M params, 77.3% top-1
EfficientNet-B7: 66M params, 84.4% top-1
```

#### 8. **ConvNeXt (2022)**
```
Key Innovation: Modernized CNN competing with ViTs
- Adapted ResNet with Transformer insights
- Layer normalization
- Larger kernels (7×7)
- GELU activation
- Fewer activations, more channels

Shows CNNs still competitive with transformers
```

---

### Object Detection Architectures

#### Two-Stage Detectors

**1. R-CNN Family**
```
R-CNN (2014):
1. Selective search → region proposals
2. CNN feature extraction per region
3. SVM classification
Slow: 47s per image

Fast R-CNN (2015):
1. CNN on full image
2. RoI pooling for proposals
3. Shared computation
10x faster than R-CNN

Faster R-CNN (2015): ⭐
1. Region Proposal Network (RPN)
2. End-to-end trainable
3. 10 FPS
4. Still widely used for accuracy

Architecture:
Backbone → RPN → RoI Align → Classification + BBox regression
```

**2. Mask R-CNN (2017)**
```
Faster R-CNN + segmentation branch
Outputs:
- Bounding boxes
- Class labels  
- Pixel-level masks

Applications: Instance segmentation
Performance: 5 FPS, high accuracy
```

#### One-Stage Detectors (Faster)

**1. YOLO (You Only Look Once)** ⭐
```
YOLOv1 (2015): 45 FPS
YOLOv3 (2018): Improved accuracy
YOLOv5 (2020): Most popular for deployment
YOLOv8 (2023): State-of-the-art

Key Features:
- Single forward pass
- Grid-based detection
- Real-time: 100+ FPS possible
- Anchor boxes
- Trade accuracy for speed

Use when: Real-time detection needed
```

**2. SSD (Single Shot Detector)**
```
Multi-scale feature maps
Default boxes at multiple scales
30 FPS on VGG backbone
Good balance: speed vs accuracy
```

**3. DETR (Detection Transformer, 2020)**
```
First transformer-based detector
No NMS (non-max suppression) needed
Bipartite matching loss
Slower but elegant architecture
```

---

### Semantic Segmentation

#### 1. **Fully Convolutional Networks (FCN, 2015)**
```
Replace FC layers with conv layers
Upsampling for pixel-wise predictions
Skip connections from encoder
Foundation for modern segmentation
```

#### 2. **U-Net (2015)** ⭐
```
Encoder-decoder with skip connections
Symmetric architecture
Excellent for medical imaging
Small data performance

Architecture:
Encoder: Conv + MaxPool (downsampling)
Decoder: UpConv + Skip (upsampling)
Skip connections: Preserve fine details
```

#### 3. **DeepLab Series**
```
DeepLabv3+ key features:
- Atrous/dilated convolutions (expanded receptive field)
- Atrous Spatial Pyramid Pooling (ASPP)
- Multi-scale context
- Encoder-decoder structure

Atrous conv: Add gaps between filter weights
Rate 2: Doubles receptive field without params
```

#### 4. **SegFormer (2021)**
```
Transformer-based segmentation
Hierarchical encoder
Lightweight MLP decoder
State-of-the-art on ADE20K
```

---

### Data Augmentation for CV

#### Geometric Transformations
```python
# Essential augmentations
Random Crop: Extract random patches
Random Flip: Horizontal/vertical
Rotation: ±15-30 degrees
Scale/Zoom: 0.8-1.2x
Translation: Shift image
Shear: Skew image
```

#### Color Augmentations
```python
Brightness: ±20%
Contrast: ±20%
Saturation: ±20%
Hue: ±10%
Random Grayscale: 10% probability
Color Jitter: Combined color changes
```

#### Advanced Techniques
```
Cutout: Random rectangular masks
MixUp: Blend two images (linear interpolation)
CutMix: Paste one image patch onto another
AutoAugment: RL-learned augmentation policies
RandAugment: Simplified AutoAugment
Mosaic: Combine 4 images (YOLO)
```

#### Medical Imaging Specific
```
Elastic deformation
Grid distortion
Gaussian blur
Add noise
Contrast normalization (CLAHE)
```

---

### Transfer Learning in CV

#### Strategy Selection

**1. Large Dataset, Similar Domain**
```
Strategy: Fine-tune all layers
Learning rate: 1e-4 to 1e-5
Unfreeze: All layers
Example: ImageNet → Custom 1000-class dataset
```

**2. Small Dataset, Similar Domain** ⭐ Most Common
```
Strategy: Freeze early layers, fine-tune last layers
Freeze: First 70-80% of layers
Unfreeze: Last few blocks + classifier
Learning rate: 1e-3 to 1e-4
Example: ImageNet → Custom 10-class dataset
```

**3. Small Dataset, Different Domain**
```
Strategy: Feature extraction only
Freeze: All conv layers
Train: Only final classifier
Learning rate: 1e-2 to 1e-3
Example: ImageNet → Medical X-rays
```

**4. Large Dataset, Different Domain**
```
Strategy: Fine-tune progressively
Start: Train classifier only
Then: Unfreeze gradually from top
Use differential learning rates
Example: ImageNet → Satellite imagery
```

#### Popular Pre-trained Backbones

```
Classification:
- ResNet-50: Balanced, 25M params
- EfficientNet-B3: Efficient, 12M params
- ConvNeXt-Base: Modern, 89M params

Detection:
- ResNet-50-FPN: Standard backbone
- EfficientDet: Efficient detection
- Swin Transformer: Transformer backbone

Segmentation:
- ResNet-101: Deep features
- HRNet: High-resolution features
- MiT (SegFormer): Transformer encoder
```

---

### CNN Optimization Techniques

#### 1. **Depthwise Separable Convolutions**
```
Standard Conv: H×W×C_in → H×W×C_out
Params: K×K×C_in×C_out

Depthwise Separable:
1. Depthwise: K×K conv per channel (C_in filters)
2. Pointwise: 1×1 conv across channels (C_out filters)

Params: K×K×C_in + C_in×C_out
Reduction: ~8-9x fewer params (for 3×3 convs)

Used in: MobileNet, EfficientNet, Xception
```

#### 2. **1×1 Convolutions (Bottlenecks)**
```
Purpose:
- Dimensionality reduction
- Cross-channel information
- Reduce computational cost

Example (ResNet bottleneck):
256 channels → 1×1 conv → 64 channels → 3×3 conv → 
64 channels → 1×1 conv → 256 channels

Reduces computation by 4x
```

#### 3. **Grouped Convolutions**
```
Split channels into groups
Each group processed independently
Reduces parameters and computation

Groups=2: Half the params/FLOPs
Groups=32: Used in ResNeXt

Trade-off: Slightly lower accuracy for efficiency
```

#### 4. **Knowledge Distillation**
```
Teacher: Large, accurate model
Student: Small, fast model

Loss = α × Hard_Loss + (1-α) × Soft_Loss
Hard: Cross-entropy with true labels
Soft: KL-divergence with teacher predictions

Temperature scaling: Softens teacher outputs
Typical α = 0.3-0.5

Results: Student 80-95% of teacher accuracy at 10x speed
```

#### 5. **Pruning**
```
Structured Pruning:
- Remove entire filters/channels
- Maintains regular structure
- Hardware-friendly

Unstructured Pruning:
- Remove individual weights
- Higher sparsity possible
- Needs sparse kernels

Magnitude-based: Remove smallest weights
Iterative: Prune → retrain → repeat
Target: 50-90% sparsity with <3% accuracy drop
```

#### 6. **Neural Architecture Search (NAS)**
```
AutoML approach to find optimal architecture
Methods:
- Reinforcement Learning (NASNet)
- Evolutionary Algorithms
- Differentiable NAS (DARTS)

Results:
- EfficientNet: NAS-designed
- Better accuracy/efficiency trade-offs
- Computationally expensive to search
```

---

### Interview Questions - CNNs & Computer Vision

**Q1: Explain how convolution works and its advantages over fully connected layers**

**Answer:** Convolution applies learnable filters that slide across the input, computing dot products at each position. A 3×3 filter with 64 channels creates 64 feature maps. 

**Advantages over FC layers:**
1. **Parameter sharing:** Same filter used across entire image (9 params vs millions)
2. **Translation invariance:** Detects features regardless of position
3. **Local connectivity:** Exploits spatial structure
4. **Hierarchical features:** Low-level → high-level features

Example: 224×224×3 image → FC would need 150K connections per neuron; Conv with 3×3 filter needs only 27 params.

---

**Q2: What is receptive field and why does it matter?**

**Answer:** Receptive field is the region of input that affects a particular neuron's activation. 

**Calculation:** Each layer increases receptive field
- 3×3 conv: +2 pixels
- 2×2 maxpool (stride 2): doubles receptive field
- After 3 conv layers (3×3): 7×7 receptive field

**Why it matters:**
- Deeper networks = larger context
- For detection: Need receptive field ≥ object size
- For segmentation: Balance local detail vs global context

**Techniques to increase:**
- Stack more layers (ResNet)
- Dilated convolutions (DeepLab)
- Larger kernels (7×7, but more params)

---

**Q3: Difference between Faster R-CNN and YOLO?**

**Answer:**

**Faster R-CNN (Two-stage):**
- Stage 1: RPN generates proposals
- Stage 2: Classify and refine boxes
- Accuracy: Higher (mAP ~40-45%)
- Speed: ~10 FPS
- Use when: Accuracy critical (medical, safety)

**YOLO (One-stage):**
- Single network forward pass
- Grid-based predictions
- Accuracy: Slightly lower (mAP ~35-40%)
- Speed: 60-100+ FPS
- Use when: Real-time needed (surveillance, robotics)

**Trade-off:** Faster R-CNN for accuracy, YOLO for speed

---

**Q4: Explain U-Net architecture and why it works well for medical imaging**

**Answer:** U-Net has symmetric encoder-decoder structure with skip connections:

**Encoder (Contracting path):**
- Conv blocks + MaxPool
- Captures context
- Reduces spatial resolution

**Decoder (Expanding path):**
- Upsampling + Conv
- Recovers spatial resolution
- Precise localization

**Skip Connections:**
- Concatenate encoder features to decoder
- Preserves fine-grained spatial information
- Critical for pixel-perfect segmentation

**Why medical imaging:**
1. Works with small datasets (hundreds of images)
2. Precise boundaries needed (tumors, organs)
3. Skip connections preserve important details
4. Data augmentation compensates for small data
5. Simple architecture, easy to train

---

**Q5: How would you handle class imbalance in object detection?**

**Answer:**

**1. Loss Function Adjustments:**
- Focal Loss: Down-weights easy examples, focuses on hard ones
  - FL = -α(1-p)^γ log(p)
  - γ=2 typical, reduces easy example contribution by 100x
  - Used in RetinaNet

**2. Sampling Strategies:**
- Hard negative mining: Sample difficult background regions
- OHEM (Online Hard Example Mining): Keep hard examples in batch
- Balanced sampling: Ensure rare classes in each batch

**3. Data-Level:**
- Oversample minority classes
- Image augmentation for rare classes
- Synthetic data generation

**4. Architecture:**
- Class-balanced loss weights
- Separate heads for different class groups

**5. Post-processing:**
- Class-specific confidence thresholds
- Lower threshold for rare classes

**Example:** In autonomous driving, pedestrians (5%) vs background (90%) → Use focal loss + hard negative mining → Improves pedestrian detection by 15-20%

---

**Q6: What is batch normalization and why is it important?**

**Answer:** Batch normalization normalizes layer inputs across the batch dimension:

```
BN(x) = γ * (x - μ_batch) / σ_batch + β
```

**Benefits:**
1. **Faster training:** 2-3x speedup, allows higher learning rates
2. **Reduces internal covariate shift:** Layer inputs remain stable
3. **Regularization effect:** Acts like dropout, reduces overfitting
4. **Less sensitive to initialization:** Weights can start with wider range

**Placement:** After conv/linear, before activation
**Parameters:** γ (scale), β (shift) - learned per channel

**Drawbacks:**
- Batch size dependency (poor with small batches)
- Different behavior train/test (uses moving averages at test)

**Alternatives:**
- Layer Norm: Better for small batches, used in transformers
- Group Norm: Groups channels, batch-independent
- Instance Norm: Per-sample, used in style transfer

---

**Q7: Explain data augmentation strategies for object detection**

**Answer:** Detection augmentation must preserve object labels and bounding boxes:

**Geometric (must update boxes):**
```python
Random Flip: Update box x-coordinates
Random Crop: Crop boxes, filter out tiny objects
Scale Jitter: Resize image + boxes proportionally
Rotation: Rotate boxes (complex)
Translation: Shift entire image + boxes
```

**Photometric (boxes unchanged):**
```python
Color jitter: Brightness, contrast, saturation
Random grayscale: 10% of time
Gaussian blur: Simulate focus issues
Add noise: Simulate sensor noise
```

**Advanced (detection-specific):**
```python
Mosaic: Combine 4 images into one (YOLO)
  - Creates multi-scale objects
  - Simulates occlusions
  - 4x more objects per batch

MixUp: Blend images + labels
CutOut: Random rectangular masks
Random Erase: Similar to CutOut
```

**Key Considerations:**
1. Don't augment boxes too small (<32 pixels)
2. Keep aspect ratios reasonable
3. Ensure objects remain in frame
4. Balance: Too much augmentation hurts
5. Use Mosaic for small object detection

---

**Q8: How to debug poor performance in a CNN?**

**Answer:** Systematic debugging approach:

**1. Overfit Single Batch First:**
```python
# Should reach 100% accuracy on 1 batch
small_batch = dataset[:8]
Train until loss → 0

If fails: Bug in model/loss/optimizer
If succeeds: Problem is in generalization
```

**2. Check Data Pipeline:**
- Visualize augmented images
- Verify labels are correct
- Check normalization (mean/std)
- Ensure no data leakage

**3. Architecture Issues:**
- Gradient flow: Check `model.parameters()` gradients
- Use `torch.autograd.detect_anomaly()`
- Visualize activations (dead ReLUs?)
- Verify receptive field is sufficient

**4. Training Dynamics:**
```
Loss not decreasing:
→ Lower learning rate
→ Check gradient magnitudes
→ Simplify model first

Loss oscillating:
→ Reduce learning rate
→ Smaller batch size
→ Gradient clipping

Validation accuracy plateaus:
→ Add regularization (dropout, weight decay)
→ More data augmentation
→ Reduce model capacity
```

**5. Metrics Analysis:**
- Confusion matrix: Which classes confused?
- Precision-Recall curve: Threshold issues?
- Visualize failures: Common patterns?

**6. Baseline Comparison:**
- Random classifier: 10% for 10 classes
- Majority class baseline
- Pre-trained model without fine-tuning

**Systematic approach:** Start simple → add complexity → monitor each change

---

## 5. Vision Transformers (ViTs)

### What Are Vision Transformers?

Vision Transformers apply the transformer architecture (from NLP) to computer vision, treating images as sequences of patches.

**Key Insight:** Images can be treated like sentences, where patches are "tokens"

---

### ViT Architecture

#### 1. **Patch Embedding**
```
Image: 224×224×3
Patch size: 16×16
Number of patches: (224/16)² = 14×14 = 196 patches

Each patch: 16×16×3 = 768 dimensions
Linear projection: 768 → D (e.g., 768)

Result: 196 tokens of dimension D
Add [CLS] token: 197 total tokens
Add positional embeddings
```

#### 2. **Transformer Encoder**
```
Standard transformer blocks (12-24 layers):

For each layer:
1. Multi-Head Self-Attention (MSA)
   - Q, K, V projections
   - Attention(Q,K,V) = softmax(QK^T/√d)V
   - 8-16 heads typical

2. Layer Normalization

3. MLP (Feed-Forward)
   - Linear → GELU → Linear
   - Hidden dim typically 4× embedding dim

4. Residual Connections
   - Around both MSA and MLP
```

#### 3. **Classification Head**
```
Extract [CLS] token
Linear layer: D → num_classes
Softmax for probabilities
```

---

### ViT Variants

#### 1. **ViT (Original, 2020)**
```
Models: ViT-B/16, ViT-L/16, ViT-H/14
Patch sizes: /16, /32 (larger patch = fewer tokens)

ViT-Base/16:
- 12 layers, 768 dim, 12 heads
- 86M parameters
- 224×224 input → 196 patches

Performance:
- Requires large datasets (ImageNet-21K)
- Surpasses ResNets with enough data
- Less inductive bias than CNNs
```

#### 2. **DeiT (Data-efficient ViT, 2021)**
```
Key Innovations:
- Knowledge distillation from CNN teacher
- Trained on ImageNet-1K only
- Distillation token alongside [CLS]

Makes ViTs practical without massive datasets
Performance: 83.1% top-1 with less data
```

#### 3. **Swin Transformer (2021)** ⭐
```
Key Innovation: Hierarchical vision transformer

Shifted Windows:
- Local attention within windows (7×7 patches)
- Shift windows between layers
- Linear complexity: O(N) vs O(N²)

Multi-scale features:
- Stage 1: 56×56 (high res, low channels)
- Stage 2: 28×28 (medium res)
- Stage 3: 14×14 (low res, high channels)
- Stage 4: 7×7 (lowest res, highest channels)

Benefits:
- Efficient: Can process high-res images
- Hierarchical: Works as backbone for detection/segmentation
- SOTA on many benchmarks

Sizes: Swin-T, S, B, L (21M-197M params)
```

#### 4. **BEiT (BERT pre-training for ViT, 2021)**
```
Self-supervised pre-training:
- Mask random patches
- Predict visual tokens (from VQ-VAE)
- Then fine-tune on downstream tasks

Improves data efficiency
```

#### 5. **MAE (Masked Autoencoder, 2022)**
```
Extreme masking:
- Mask 75% of patches
- Encoder processes only visible patches
- Decoder reconstructs all patches

Very efficient pre-training
Strong performance on ImageNet
```

---

### ViT vs CNN Comparison

| Aspect | CNN | ViT |
|--------|-----|-----|
| **Inductive bias** | Strong (locality, translation equivariance) | Weak (learns from data) |
| **Data efficiency** | Good (works with small data) | Poor (needs large datasets) |
| **Computation** | Efficient (local operations) | Expensive (global attention O(N²)) |
| **Receptive field** | Gradually increases | Global from layer 1 |
| **Scalability** | Diminishing returns | Scales well with data/model size |
| **Interpretability** | Hard to visualize | Attention maps easier |
| **Best for** | Small/medium datasets, efficiency | Large datasets, max performance |

---

### Hybrid Architectures

#### 1. **Early Fusion (ViT with CNN stem)**
```
CNN stem: First few conv layers (downsampling)
Then: Transformer on smaller feature maps
Benefits: CNN inductive bias + Transformer capacity
Example: ViT with ResNet stem
```

#### 2. **Late Fusion (CNN backbone + Transformer head)**
```
CNN: Extract hierarchical features
Transformer: Attend over spatial features
Used in: Detection (DETR), Segmentation
```

#### 3. **Interleaved (ConvNeXt approach)**
```
Modernized CNN with Transformer insights:
- Larger kernels (7×7 like ViT patches)
- LayerNorm instead of BatchNorm
- GELU activation
- Inverted bottlenecks

Result: CNN that matches ViT performance
```

---

### Vision Transformers for Detection & Segmentation

#### 1. **DETR (Detection Transformer, 2020)**
```
Architecture:
CNN backbone → Flatten → Transformer → Prediction heads

Key Features:
- No NMS (non-max suppression)
- Set prediction with Hungarian matching
- Bipartite matching loss
- 100 object queries

Pros: Elegant, end-to-end
Cons: Slow convergence, high compute
```

#### 2. **Deformable DETR**
```
Improvements over DETR:
- Deformable attention (attend to sparse locations)
- Multi-scale features
- 10x faster convergence

Performance: 50+ mAP on COCO
```

#### 3. **SegFormer**
```
Encoder: Hierarchical transformer (like Swin)
Decoder: Lightweight MLP (not transformer!)

Benefits:
- No positional encodings needed
- Multi-scale features
- Efficient: 4M-85M params
- SOTA on ADE20K segmentation
```

#### 4. **Mask2Former**
```
Unified architecture:
- Semantic segmentation
- Instance segmentation  
- Panoptic segmentation

Masked attention transformer decoder
SOTA across all segmentation tasks
```

---

### Optimizing Vision Transformers

#### 1. **Efficient Attention**
```
Problem: Standard attention O(N²) complexity

Solutions:

Linear Attention:
- Kernel approximations
- O(N) complexity
- Slight accuracy drop

Sparse Attention:
- Local windows (Swin)
- Strided attention
- Dilated attention

Linformer:
- Low-rank attention approximation
- K, V projected to lower dimension

Flash Attention:
- IO-aware algorithm
- 2-4x faster, less memory
- No approximation!
```

#### 2. **Knowledge Distillation**
```
Teacher: ViT-Large
Student: ViT-Small

Distillation strategies:
- Hard labels: Regular classification
- Soft labels: Teacher predictions
- Attention distillation: Match attention maps
- Feature distillation: Match intermediate features

Results: 90-95% teacher performance at 3x speed
```

#### 3. **Pruning & Quantization**
```
Token Pruning:
- Identify important tokens by attention
- Prune unimportant tokens progressively
- 30-50% FLOPs reduction

Quantization:
- INT8 quantization: 4x smaller, 2-3x faster
- QAT (Quantization-Aware Training)
- <1% accuracy drop

Layer Dropping:
- Skip transformer layers during inference
- 20-30% speedup
```

#### 4. **Neural Architecture Search**
```
AutoFormer: NAS for Vision Transformers
- Search for optimal depth, width, heads
- Multi-objective optimization (accuracy vs FLOPs)
- Better Pareto frontier than manual design
```

---

### Interview Questions - Vision Transformers

**Q1: How does ViT process images differently than CNNs?**

**Answer:** 

**CNN Approach:**
- Convolutions apply local filters
- Builds hierarchical features (edges → textures → objects)
- Strong inductive bias (locality, translation equivariance)
- Receptive field grows gradually

**ViT Approach:**
- Split image into patches (16×16)
- Treat patches as tokens (like words)
- Self-attention relates all patches globally
- Weak inductive bias, learns from data

**Key Difference:** 
- CNN: Local → global (bottom-up)
- ViT: Global from start (all patches attend to all)

**Trade-off:**
- CNN: Better with small data, efficient
- ViT: Better with large data, scalable

---

**Q2: Why does ViT need more data than CNNs?**

**Answer:**

**CNNs have strong inductive biases:**
1. **Locality:** Convolutions assume nearby pixels are related
2. **Translation equivariance:** Feature detected anywhere in image
3. **Hierarchy:** Low → mid → high level features
4. **Parameter sharing:** Same filter across entire image

**ViTs have weak inductive bias:**
- Attention can attend anywhere (no locality assumption)
- Must learn spatial relationships from data
- Positional embeddings are learned, not built-in

**Result:**
- ViT on ImageNet-1K: 77% accuracy (worse than ResNet)
- ViT on ImageNet-21K → fine-tune on 1K: 88% accuracy (better!)

**Solutions:**
- Pre-train on large datasets (JFT-300M, ImageNet-21K)
- Use DeiT with distillation
- Hybrid models (CNN stem + ViT)
- Data augmentation (RandAugment, MixUp)

---

**Q3: Explain Swin Transformer's shifted window approach**

**Answer:**

**Problem with standard ViT:**
- Global attention: O(N²) complexity
- Can't process high-resolution images efficiently

**Swin Solution: Window-based Attention**

**Layer l (regular windows):**
```
Divide 56×56 feature map into 8×8 windows
Each window: 7×7 patches
Attention within each window only
Complexity: O(7² × 56²) = O(N) linear!
```

**Layer l+1 (shifted windows):**
```
Shift windows by (3,3) patches
Now windows overlap previous boundaries
Enables cross-window communication
```

**Benefits:**
1. **Efficiency:** Linear complexity vs quadratic
2. **Hierarchical:** Multi-scale features like CNNs
3. **Cross-window info:** Shifting enables global context
4. **High-resolution:** Can process 640×640 images

**Why it works:** Local attention (like CNN) + shifting (global context) = best of both worlds

---

**Q4: When would you choose ViT vs CNN for production?**

**Answer:**

**Choose CNN when:**
- Small dataset (<100K images)
- Need efficiency (mobile, edge devices)
- Limited compute budget
- Fast inference critical
- Domain has strong spatial structure
- Example: Medical imaging (10K scans), real-time mobile app

**Choose ViT when:**
- Large dataset (1M+ images) or pre-trained available
- Maximum accuracy needed
- Have compute resources
- Fine-tuning from large pre-trained model
- Can tolerate higher latency
- Example: ImageNet classification, content moderation at scale

**Choose Swin Transformer when:**
- Need ViT performance + CNN efficiency
- Detection/segmentation tasks
- Multi-scale features important
- High-resolution images
- Example: Medical image segmentation, satellite imagery

**Hybrid approach:**
- CNN backbone → ViT head
- Best initial choice: Start with CNN/Swin, upgrade to ViT if needed

---

**Q5: How does self-attention work in ViTs?**

**Answer:**

**Self-Attention Mechanism:**

```python
Input: Sequence of patch embeddings X = [x1, x2, ..., xN]
Dimension: N×D (196 patches, 768 dims)

1. Project to Q, K, V:
   Q = XW_Q  # Queries
   K = XW_K  # Keys  
   V = XW_V  # Values

2. Compute attention scores:
   Attention = softmax(QK^T / √d_k)
   # Shape: N×N matrix (each patch attends to all)

3. Weight and sum values:
   Output = Attention × V
```

**Multi-Head Attention:**
```
8-12 parallel attention heads
Each head: Different W_Q, W_K, W_V
Concat all heads → Linear projection

Benefit: Attend to different aspects (color, texture, shape)
```

**What it learns:**
- Early layers: Local patterns (similar to CNN)
- Middle layers: Object parts
- Late layers: Semantic relationships

**Example:** 
- Dog image → Head 1 attends to face, Head 2 to body, Head 3 to background
- Attention map shows which patches are important for each patch

**Computational cost:** O(N²×D) - quadratic in sequence length

---

## 6. Model Optimization & Inference

### Quantization

Reduce numerical precision of weights and activations to speed up inference and reduce model size.

#### Types of Quantization

**1. Post-Training Quantization (PTQ)**
```
Quantize trained model without retraining
Fast: Minutes to hours
Accuracy: 1-3% drop typically

Methods:
- Dynamic quantization: Weights static, activations dynamic
- Static quantization: Both weights and activations static
- Weight-only: Quantize weights, activations stay FP32

Best for: Quick deployment, acceptable accuracy loss
```

**2. Quantization-Aware Training (QAT)**
```
Simulate quantization during training
Learns to be robust to quantization
Accuracy: <1% drop
Training time: 1.2-2x longer

Best for: Production models, maximum accuracy
```

#### Precision Levels

**FP32 (Full Precision) - Baseline**
```
32 bits per number
Range: ±3.4×10³⁸
Precision: ~7 decimal digits
Size: 100%
Speed: 1x
```

**FP16 (Half Precision)**
```
16 bits per number
Range: ±65,504
Precision: ~3 decimal digits
Size: 50%
Speed: 2-3x faster (on modern GPUs)
Use: Mixed precision training, inference

Issues:
- Smaller range (overflow/underflow)
- Less precision (accuracy issues)
Solution: Keep master copy in FP32
```

**INT8 (8-bit Integer)** ⭐ Most Common
```
8 bits per number
Range: -128 to 127 (signed) or 0-255 (unsigned)
Size: 25% of FP32
Speed: 2-4x faster
Accuracy drop: 1-3%

Quantization formula:
Q = round(R / S) + Z
Where:
- R: Real (FP32) value
- S: Scale factor  
- Z: Zero point
- Q: Quantized value

Dequantization:
R = S × (Q - Z)
```

**INT4 (4-bit)** - Emerging
```
4 bits per number
Range: -8 to 7 or 0-15
Size: 12.5% of FP32
Speed: 3-5x faster
Accuracy drop: 2-5%

Used in: LLMs (QLoRA), edge devices
Requires careful calibration
```

**Binary/Ternary (1-2 bit)**
```
Extreme quantization
Values: {-1, +1} or {-1, 0, +1}
Size: 3-6% of FP32
Accuracy drop: 5-15%
Use: Highly constrained devices only
```

#### Quantization Techniques

**1. Symmetric Quantization**
```python
# Simpler, centered at zero
Q = round(R / S)
S = max(|R_min|, |R_max|) / 127

# Efficient: No zero-point offset
# Less precise: May waste range
```

**2. Asymmetric Quantization**
```python
# More precise range usage
Q = round(R / S) + Z
S = (R_max - R_min) / 255
Z = round(-R_min / S)

# Better accuracy: Uses full range
# Slower: Requires zero-point calc
```

**3. Per-Tensor vs Per-Channel**
```
Per-Tensor:
- Single scale for entire tensor
- Faster
- Less accurate

Per-Channel:
- Different scale per output channel
- Slower
- 1-2% better accuracy
- Preferred for weights
```

**4. Calibration (for PTQ)**
```
Need calibration data to find scale factors

Methods:
1. MinMax: S = (max - min) / 255
   - Simple, but outliers hurt

2. Percentile: Use 99.9th percentile
   - Robust to outliers
   - Clips extreme values

3. KL Divergence: Minimize information loss
   - Most accurate
   - Computationally expensive

Typical: 100-1000 calibration samples
```

---

### Pruning

Remove unnecessary weights to reduce model size and speed up inference.

#### Types of Pruning

**1. Unstructured Pruning**
```
Remove individual weights
Sparsity pattern: Irregular

Pros:
- Higher sparsity (90%+)
- More aggressive size reduction

Cons:
- Irregular memory access
- Needs sparse kernels (not all hardware)
- Limited speedup without specialized hardware

Typical: 50-90% weights removed
Accuracy drop: <2% with fine-tuning
```

**2. Structured Pruning** ⭐
```
Remove entire structures:
- Channels/filters
- Attention heads
- Layers
- Blocks

Pros:
- Regular structure maintained
- Works on any hardware
- Real speedup (2-3x)

Cons:
- Lower max sparsity (50-70%)
- Requires retraining

Example:
64 filters → prune 32 → 32 filters
50% reduction in layer computation
```

#### Pruning Methods

**1. Magnitude-based Pruning**
```python
# Simplest method
# Remove smallest weights

mask = (abs(weight) > threshold)
weight = weight * mask

# Can be global or layer-wise
# Works well in practice
```

**2. Gradient-based Pruning**
```python
# Importance = weight × gradient
importance = abs(weight * grad)

# Remove low-importance weights
# Considers training dynamics
```

**3. Lottery Ticket Hypothesis**
```
Finding winning subnetworks:

1. Train network to convergence
2. Identify and keep important weights
3. Reset to initialization
4. Train sparse network (with mask)

Discovery: Sparse networks can match full network
Requires: Multiple retraining cycles
```

**4. One-Shot Pruning**
```
Prune once, fine-tune briefly
Fast but less optimal
Common in production

Steps:
1. Train full model
2. Prune 50% of weights
3. Fine-tune 5-10 epochs
```

**5. Iterative Pruning** ⭐
```
Gradual pruning with retraining
Better accuracy than one-shot

Schedule:
Epoch 0: 0% pruned
Epoch 20: 25% pruned
Epoch 40: 50% pruned
Epoch 60: 75% pruned

Each step: Train until convergence
```

#### Pruning Strategies

**Global Pruning:**
```
Single threshold across all layers
Removes weakest weights globally

Pro: Optimal sparsity distribution
Con: Some layers may be over-pruned
```

**Layer-wise Pruning:**
```
Different sparsity per layer
Typically:
- Early layers: 20-40% (preserve low-level features)
- Middle layers: 60-80% (most redundancy)
- Final layers: 40-60% (important for classification)
```

**Sensitivity Analysis:**
```
Measure accuracy drop vs sparsity per layer
Prune less-sensitive layers more aggressively

Process:
1. For each layer: prune 10%, 20%, ..., 90%
2. Measure accuracy drop
3. Set sparsity targets based on sensitivity
```

---

### Knowledge Distillation

Transfer knowledge from large "teacher" model to small "student" model.

#### Basic Knowledge Distillation

```python
# Teacher: Large, accurate model (frozen)
# Student: Small, fast model (training)

# Loss function
loss = α * hard_loss + (1-α) * soft_loss

# Hard loss: Regular cross-entropy
hard_loss = CrossEntropy(student_logits, true_labels)

# Soft loss: Match teacher's probabilities
teacher_probs = softmax(teacher_logits / T)
student_probs = softmax(student_logits / T)
soft_loss = KL_Divergence(student_probs, teacher_probs)

# Temperature T: Controls softness (typical: 3-10)
# Alpha α: Balance parameter (typical: 0.3-0.5)
```

**Temperature Scaling:**
```
Low T (1-2): Sharper distribution (close to hard labels)
High T (5-10): Softer distribution (reveals class similarities)

Example with T=5:
Teacher logits: [3.0, 1.5, 0.5]
Hard labels: [1, 0, 0]
Soft probs: [0.68, 0.25, 0.07]  ← Student learns this

Why it works: Soft labels encode dark knowledge
- Class similarities
- Uncertainty information
- Ranking between classes
```

#### Advanced Distillation Techniques

**1. Feature Distillation**
```python
# Match intermediate layer outputs
student_feature = student.layer3(x)
teacher_feature = teacher.layer3(x)

feature_loss = MSE(student_feature, teacher_feature)

# Often need adaptation layer if dimensions differ
adapted = adapter(student_feature)
feature_loss = MSE(adapted, teacher_feature)
```

**2. Attention Distillation**
```python
# For transformers: Match attention maps
student_attn = student.attention(Q, K, V)
teacher_attn = teacher.attention(Q, K, V)

attn_loss = MSE(student_attn, teacher_attn)

# Helps student learn what to focus on
```

**3. Relation Distillation**
```python
# Match relationships between samples
# Not just individual predictions

def pairwise_distances(features):
    # Compute distance matrix
    return pairwise_distances

student_relations = pairwise_distances(student_features)
teacher_relations = pairwise_distances(teacher_features)

relation_loss = MSE(student_relations, teacher_relations)
```

**4. Self-Distillation**
```python
# Use model's own predictions as teacher
# Useful for ensemble or temporal teacher

# Ensemble self-distillation:
teacher_pred = ensemble_of_students.predict(x)
student_loss = KL(student_pred, teacher_pred)

# Temporal self-distillation:
teacher = previous_epoch_model.eval()
```

#### Distillation Applications

**Teacher → Student Size Ratios:**
```
Conservative: 2-3x reduction (95-98% accuracy retained)
  ResNet-50 → ResNet-18
  BERT-large → BERT-small

Aggressive: 10-20x reduction (85-92% accuracy retained)
  GPT-3 175B → GPT-3 1.3B
  ResNet-152 → MobileNetV2

Extreme: 100x+ reduction (70-85% accuracy retained)
  BERT → DistilBERT (6 layers vs 12)
```

---

### Model Compilation & Optimization

#### TensorRT (NVIDIA)

```
NVIDIA's inference optimization engine

Optimizations:
1. Layer fusion: Merge conv+BN+ReLU → single kernel
2. Kernel auto-tuning: Select fastest implementation
3. Precision calibration: Automatic INT8 quantization
4. Memory optimization: Reduce memory footprint

Speedup: 2-10x faster than PyTorch

Use cases:
- NVIDIA GPUs (datacenter, edge)
- Video streaming
- Autonomous vehicles

Limitations:
- NVIDIA hardware only
- Some ops not supported
- Harder to debug
```

**Usage:**
```python
import tensorrt as trt

# Convert PyTorch → ONNX → TensorRT
model = torch.load('model.pth')
torch.onnx.export(model, x, 'model.onnx')

# Build TensorRT engine
engine = build_engine('model.onnx')

# Run inference (5-10x faster)
output = engine.infer(input)
```

#### ONNX Runtime

```
Cross-platform inference engine

Supported hardware:
- CPU (x86, ARM)
- GPU (NVIDIA, AMD, Intel)
- NPU/TPU (mobile, edge)

Optimizations:
- Graph optimization
- Kernel fusion
- Memory planning
- Quantization

Speedup: 2-5x faster than native frameworks

Benefits:
- Framework agnostic (PyTorch, TF)
- Wide hardware support
- Production-ready
```

#### TorchScript

```
PyTorch's JIT compilation

Two modes:

1. Tracing:
   traced = torch.jit.trace(model, example_input)
   # Records operations on example input
   # Fast, but no control flow

2. Scripting:
   scripted = torch.jit.script(model)
   # Analyzes Python code
   # Supports control flow (if/for)

Benefits:
- No Python overhead
- Graph optimization
- 1.5-3x speedup
- Easy deployment (no Python needed)
```

#### Operator Fusion

```
Combine multiple ops into single kernel

Example fusions:
1. Conv + BatchNorm + ReLU → Single fused kernel
   Before: 3 kernel launches, 3 memory reads
   After: 1 kernel launch, 1 memory read
   Speedup: 2-3x

2. Attention fusion (FlashAttention)
   Before: QK^T, softmax, output (3 kernels)
   After: Single fused kernel
   Speedup: 3-5x, 4x less memory

3. LayerNorm + Linear
   Before: Separate kernels
   After: Fused
   Speedup: 1.5-2x

Benefits:
- Reduced memory bandwidth
- Fewer kernel launches
- Better cache utilization
```

---

### Hardware-Specific Optimizations

#### GPU Optimization

**1. Batch Size Tuning**
```
Small batch (1-8): Underutilizes GPU
Optimal batch (16-128): Saturates compute
Too large: OOM error

Find optimal:
- Start with power of 2 (16, 32, 64...)
- Increase until GPU memory ~80% full
- Watch for throughput vs latency trade-off
```

**2. Mixed Precision (FP16)**
```python
# Automatic Mixed Precision (AMP)
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    output = model(input)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()

# Speedup: 2-3x on modern GPUs (Volta+)
# Memory: 50% reduction
```

**3. Kernel Fusion**
```
Use torch.compile() (PyTorch 2.0+)
Automatic fusion and optimization

model = torch.compile(model)
# First run: Compile (slow)
# Subsequent: 30-100% faster
```

**4. Memory Optimization**
```python
# Gradient checkpointing (trade compute for memory)
from torch.utils.checkpoint import checkpoint

output = checkpoint(layer, input)
# Recomputes activations during backward
# 50% memory reduction, 20% slowdown

# Clear cache between batches
torch.cuda.empty_cache()
```

#### CPU Optimization

**1. Threading**
```python
import torch

# Set number of threads
torch.set_num_threads(4)

# For inference
torch.set_num_interop_threads(1)  # Ops parallelism
torch.set_num_threads(4)  # Intra-op parallelism
```

**2. ONNX Runtime (CPU)**
```
Optimizations:
- SIMD instructions (AVX2, AVX512)
- Graph optimization
- Memory layout optimization

Speedup: 2-4x over vanilla PyTorch CPU
```

**3. Quantization (INT8)**
```
Critical for CPU inference
4x smaller, 2-4x faster
<2% accuracy drop

Use: Intel Neural Compressor, ONNX Runtime
```

#### Edge Device Optimization (Mobile, IoT)

**1. TensorFlow Lite**
```
For mobile (Android, iOS)

Optimizations:
- INT8 quantization
- Op fusion
- Custom ops for mobile hardware

Model size: 75-90% reduction
Speed: 2-3x faster
```

**2. Core ML (iOS)**
```
Apple's ML framework

Features:
- Neural Engine support (ANE)
- INT8/FP16 quantization
- Model encryption

Performance: 10-100x faster than CPU (using ANE)
```

**3. Mobile-Specific Architectures**
```
MobileNet: Depthwise separable convs
EfficientNet-Lite: No squeeze-excite
TinyML models: <1MB size

Target: <100ms latency, <50MB size
```

---

### Inference Optimization Checklist

**Model-Level:**
- [ ] Quantization (INT8 minimum)
- [ ] Pruning (50% structured)
- [ ] Knowledge distillation (if possible)
- [ ] Optimize architecture (bottlenecks, depthwise)

**Compilation:**
- [ ] Convert to ONNX/TensorRT/TorchScript
- [ ] Enable operator fusion
- [ ] Tune for target hardware

**Runtime:**
- [ ] Batch requests when possible
- [ ] Use appropriate precision (FP16 for GPU)
- [ ] Set optimal thread count (CPU)
- [ ] Pin memory for data loading
- [ ] Use async execution

**Deployment:**
- [ ] Profile end-to-end latency
- [ ] Monitor memory usage
- [ ] A/B test accuracy vs baseline
- [ ] Set up fallback for edge cases

---

### Interview Questions - Optimization & Inference

**Q1: Explain INT8 quantization and when to use it**

**Answer:**

**What it is:**
INT8 quantization converts FP32 weights (32 bits) to INT8 (8 bits), reducing model size by 75% and speeding up inference 2-4x.

**How it works:**
```
Quantization: Q = round(R / scale) + zero_point
Dequantization: R = scale × (Q - zero_point)

Where:
- R: Original FP32 value
- Q: Quantized INT8 value
- scale: (max - min) / 255
- zero_point: Offset for asymmetric quantization
```

**When to use:**
✅ Production inference (deploy time)
✅ CPU-based inference (huge speedup)
✅ Edge devices (mobile, IoT)
✅ Large models where size/speed critical
✅ Acceptable 1-3% accuracy drop

**When NOT to use:**
❌ Training (needs FP32/FP16 gradients)
❌ <1% accuracy drop unacceptable
❌ Small models (overhead not worth it)

**Implementation:**
- **PTQ (Post-Training Quantization):** Fast, 1-3% drop
- **QAT (Quantization-Aware Training):** Slower, <1% drop

**Example:** 100MB model → 25MB, 50ms → 15ms latency

---

**Q2: What is knowledge distillation and why does it work?**

**Answer:**

**What it is:**
Transfer knowledge from large "teacher" model to small "student" model using soft labels instead of just hard labels.

**Why it works:**
```
Hard labels: [0, 1, 0, 0, 0]  ← Only correct class
Soft labels: [0.05, 0.70, 0.15, 0.08, 0.02]  ← Class similarities

Soft labels encode "dark knowledge":
- Cat (70%) vs Dog (15%) → They're similar!
- Cat (70%) vs Car (2%) → Very different
- Student learns these relationships
```

**Loss function:**
```python
Total loss = α × hard_loss + (1-α) × soft_loss

hard_loss = CrossEntropy(student_preds, true_labels)
soft_loss = KL_Divergence(
    softmax(student_logits/T),
    softmax(teacher_logits/T)
)

T = temperature (3-10, higher = softer)
α = 0.3-0.5 (balance parameter)
```

**Results:**
- Student gets 90-95% of teacher accuracy
- 5-10x smaller and faster
- Better than training student from scratch

**Applications:**
- Deploy to mobile (teacher=cloud model)
- Compress for production (teacher=ensemble)
- Transfer to different architecture

**Example:** BERT-large (340M) → DistilBERT (66M), keeps 97% accuracy, 2x faster

---

**Q3: Compare structured vs unstructured pruning**

**Answer:**

**Unstructured Pruning:**
```
Remove individual weights
Pattern: Irregular, sparse

Pros:
- Higher sparsity (90%+ possible)
- More aggressive compression
- Theoretical 10x speedup

Cons:
- Irregular memory access
- Needs sparse kernels (limited hardware)
- Actual speedup: 1-2x without specialized hardware
- Harder to deploy

Example:
Weight matrix before: [[0.5, 0.2], [0.1, 0.8]]
After (50% sparse): [[0.5, 0], [0, 0.8]]
```

**Structured Pruning:** ⭐
```
Remove entire structures (filters, channels, heads)
Pattern: Regular, dense

Pros:
- Works on any hardware
- Real speedup: 2-3x immediately
- Maintains regular structure
- Easy to deploy

Cons:
- Lower max sparsity (50-70%)
- Requires more careful selection
- May hurt accuracy more

Example:
64 filters → remove 32 → 32 filters
Direct 50% computation reduction
```

**When to use each:**
```
Unstructured:
- Research experiments
- Specialized hardware (NVIDIA A100 sparsity)
- Maximum compression needed

Structured: ⭐ RECOMMENDED FOR PRODUCTION
- Production deployment
- Standard hardware (CPU, GPU)
- Need guaranteed speedup
- Mobile/edge devices
```

**Practical approach:**
1. Start with structured pruning (50%)
2. If needed, add unstructured (75-80% total)
3. Requires specialized kernels for speedup

---

**Q4: How to optimize model for mobile deployment?**

**Answer:** Systematic mobile optimization pipeline:

**1. Architecture Selection**
```
Mobile-friendly architectures:
- MobileNetV3: 5M params, 56 ms (phone)
- EfficientNet-Lite: Optimized for mobile
- Avoid: Large models, group norms, complex ops

Target specs:
- Size: <50 MB
- Latency: <100 ms
- Memory: <200 MB RAM
```

**2. Quantization** ⭐ Critical
```
INT8 quantization:
- Size: 75% reduction (200MB → 50MB)
- Speed: 2-4x faster on mobile CPU
- Accuracy: <2% drop with QAT

Implementation:
- TensorFlow Lite: Full INT8 support
- Core ML: INT8 + Neural Engine
- PyTorch Mobile: FP16/INT8
```

**3. Pruning**
```
Structured channel pruning:
- 50% channels removed
- 2x speedup
- 2-3% accuracy drop

Focus on middle layers (most redundancy)
```

**4. Knowledge Distillation**
```
Teacher: ResNet-50 (25M params)
Student: MobileNetV3 (5M params)
Retain: 90-95% teacher accuracy
```

**5. Operator Optimization**
```
Replace expensive ops:
- Depthwise separable convs
- Avoid: Large kernels (7×7), GroupNorm
- Use: ReLU6 (mobile-optimized)
```

**6. Framework Conversion**
```
PyTorch → ONNX → TensorFlow Lite
or
PyTorch → Core ML (iOS)

Enable optimizations:
- Operator fusion
- Constant folding
- Dead code elimination
```

**7. Testing & Profiling**
```
Test on real devices:
- iPhone 12+, Samsung S21+
- Measure actual latency
- Profile memory usage
- Test battery impact

Tools:
- Xcode Instruments (iOS)
- Android Studio Profiler
```

**Example Pipeline:**
```
ResNet-50 (98 MB, 150ms) →
1. MobileNetV3 architecture (22 MB, 80ms) →
2. Knowledge distillation (22 MB, 80ms, better accuracy) →
3. INT8 quantization (5.5 MB, 25ms) →
4. Structured pruning 50% (2.8 MB, 15ms) →
Final: 2.8 MB, 15ms, 94% original accuracy
```

**Deployment checklist:**
- [ ] Model <50 MB
- [ ] Latency <100 ms
- [ ] Accuracy within 5% of baseline
- [ ] Tested on target devices
- [ ] Battery impact acceptable

---

**Q5: Explain the latency-throughput trade-off in inference**

**Answer:**

**Latency vs Throughput:**
```
Latency: Time for single request (ms per request)
Throughput: Requests per second (requests/sec)

Often inversely related with batching
```

**Scenarios:**

**1. Real-time (Latency-critical)**
```
Examples:
- Video conferencing (face detection)
- Autonomous vehicles
- Interactive apps

Strategy:
- Batch size = 1
- Optimize for single request
- FP16/INT8, TensorRT
- Multiple model instances

Result:
- Latency: 10ms ✓
- Throughput: 100 req/s
- GPU utilization: 30%
```

**2. Batch Processing (Throughput-critical)**
```
Examples:
- Offline image processing
- Batch predictions
- Data pipelines

Strategy:
- Large batch size (32-128)
- Maximize GPU utilization
- Operator fusion, mixed precision

Result:
- Latency: 100ms per batch (avg 3ms/image)
- Throughput: 10,000 req/s
- GPU utilization: 90% ✓
```

**3. Hybrid (Online serving)**
```
Strategy:
- Dynamic batching
- Collect requests for 10-50ms
- Process as batch
- Individual responses

Result:
- Latency: 20-50ms (acceptable for many apps)
- Throughput: 1,000+ req/s
- GPU utilization: 70-80%
```

**Optimization tactics:**

**For latency:**
```
- Batch size = 1
- Model compilation (TorchScript, TensorRT)
- Quantization (INT8)
- Smaller models
- Multiple inference instances
```

**For throughput:**
```
- Large batch size (64-128)
- Mixed precision (FP16)
- Efficient GPU utilization
- Request queuing
- Single large GPU vs multiple small
```

**Example:**
```
Model: ResNet-50
Hardware: NVIDIA T4 GPU

Batch 1:
- Latency: 8ms
- Throughput: 125 img/s
- GPU: 25%

Batch 32:
- Latency: 50ms (avg 1.6ms/img)
- Throughput: 2000 img/s
- GPU: 85%

Batch 128:
- Latency: 180ms (avg 1.4ms/img)
- Throughput: 3200 img/s
- GPU: 95%
```

**Decision framework:**
```
Latency SLA < 20ms? → Batch 1-4, optimize for latency
Throughput > 1000 req/s? → Dynamic batching (batch 16-32)
Cost-sensitive? → Maximize throughput (batch 64-128)
```

**Production best practice:**
- Profile your workload
- Measure p50, p95, p99 latency
- Set batch size based on SLA
- Monitor GPU utilization
- Use dynamic batching for flexibility

---

## 7. Vector Databases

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
   - Most common in NLP

2. **Euclidean Distance** (0 to ∞)
   - L2 distance
   - Best for: Computer vision
   - 0 = identical

3. **Dot Product** (-∞ to ∞)
   - Unnormalized cosine
   - Fast computation
   - Assumes normalized vectors

### Popular Vector Databases

#### 1. **Pinecone** ⭐
- Fully managed cloud
- Very fast (< 10ms queries)
- Auto-scaling
- Best for: Production, ease of use
- Limitation: Cloud-only, cost

#### 2. **Weaviate**
- Open-source + managed
- GraphQL API
- Hybrid search (vector + keyword)
- Best for: Complex queries

#### 3. **Milvus**
- Open-source
- Highly scalable (billions of vectors)
- GPU support
- Best for: Large scale, on-prem

#### 4. **Qdrant**
- Open-source, Rust-based
- Fast and memory-efficient
- Filtering support
- Best for: Performance-critical apps

#### 5. **Chroma**
- Open-source
- Simple, developer-friendly
- Best for: Prototyping, small projects

---

### Interview Questions - Vector Databases

**Q1: When to use vector DB vs traditional DB?**

**Answer:**

**Use Vector DB when:**
- Semantic search needed
- Similarity-based retrieval
- RAG applications
- Recommendation systems
- Embeddings storage (millions+)

**Use Traditional DB when:**
- Exact match queries
- Structured data
- ACID transactions
- Complex joins
- Relational data

---

**Q2: How does ANN (Approximate Nearest Neighbor) work?**

**Answer:** ANN trades perfect accuracy for speed:

**Exact search:** Compare query to ALL vectors (slow)
**ANN:** Use indexes (HNSW, IVF) to search subset

**HNSW (Hierarchical Navigable Small World):**
- Graph-based index
- Multi-layer skip lists
- Fast: Log(n) search time
- High recall (95-99%)

**Trade-off:** 1-5% recall loss for 100x speedup

---

## 8. FastAPI

### Why FastAPI?

- **Fast:** High performance (Starlette + Pydantic)
- **Type hints:** Automatic validation
- **Async:** Native async/await support
- **Auto docs:** Swagger UI + ReDoc
- **Production-ready:** Used by Netflix, Uber

### Basic API

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class PredictionRequest(BaseModel):
    text: str
    max_tokens: int = 100

@app.post("/predict")
async def predict(request: PredictionRequest):
    # Your model inference
    result = model.generate(request.text)
    return {"prediction": result}
```

### Key Features

**1. Dependency Injection**
```python
async def get_db():
    db = Database()
    try:
        yield db
    finally:
        db.close()

@app.get("/items")
async def read_items(db = Depends(get_db)):
    return db.query_items()
```

**2. Background Tasks**
```python
from fastapi import BackgroundTasks

def log_prediction(text: str, result: str):
    # Log to database
    pass

@app.post("/predict")
async def predict(text: str, bg: BackgroundTasks):
    result = model.predict(text)
    bg.add_task(log_prediction, text, result)
    return {"result": result}
```

**3. Middleware**
```python
@app.middleware("http")
async def add_process_time(request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    response.headers["X-Process-Time"] = str(duration)
    return response
```

---

### Interview Questions - FastAPI

**Q1: Async vs sync routes in FastAPI?**

**Answer:**
- **async def:** For I/O-bound ops (DB, API calls)
- **def:** For CPU-bound ops (ML inference)
- FastAPI handles both correctly

---

**Q2: How to handle rate limiting?**

**Answer:**
1. Use middleware/dependency
2. Track requests in Redis
3. Return 429 when exceeded
4. Include rate limit headers

---

## 9. Communication Skills

### Technical Communication

#### SCQA Framework
- **Situation:** Current state
- **Complication:** The problem
- **Question:** What needs solving
- **Answer:** Your solution

### Behavioral Interviews

#### STAR Method
- **Situation:** Set context
- **Task:** Your responsibility
- **Action:** What you did
- **Result:** Outcome with metrics

---

## 10. System Design

### LLM Inference System

**Architecture:**
```
Load Balancer → API → Model Server → Cache → Queue → Monitoring
```

**Key optimizations:**
- Quantization (INT8)
- Request batching
- KV-cache reuse
- Multi-GPU deployment

### RAG System

**Pipeline:**
```
Ingestion: Doc → Chunks → Embeddings → Vector DB
Retrieval: Query → Embedding → Search → Rerank
Generation: LLM + Context → Answer
```

---

## 11. Behavioral Questions

Prepare 2-3 STAR stories covering:
- Technical challenge overcome
- Collaboration/conflict
- Learning/adaptation
- Failure/lesson learned

---

## Final Checklist

### Before Interview
- [ ] Review past projects
- [ ] Prepare 3 STAR stories
- [ ] Practice coding examples
- [ ] Research company's AI products
- [ ] Prepare questions

### Key Topics to Master
- [ ] LoRA/QLoRA parameters
- [ ] CNN architectures & optimization
- [ ] ViT vs CNN trade-offs
- [ ] Quantization & pruning
- [ ] Evaluation metrics
- [ ] Vector DB comparison
- [ ] System design patterns

---

## Quick Reference

### CNN Key Architectures
```
ResNet: Residual connections, 25M-60M params
EfficientNet: Compound scaling, 5M-66M params
MobileNet: Depthwise separable, 4M-5M params
U-Net: Encoder-decoder, medical imaging
YOLO: One-stage detection, real-time
```

### Vision Transformers
```
ViT: Patch-based, needs large data
Swin: Shifted windows, hierarchical
DeiT: Distillation, data-efficient
SegFormer: MLP decoder, segmentation
```

### Optimization Techniques
```
Quantization: INT8 (4x smaller, 2-4x faster)
Pruning: 50-70% structured sparsity
Distillation: 90-95% teacher accuracy
Mobile: MobileNet + INT8 + pruning
```

---

## Good Luck! 🚀

**Remember:**
- Show your thought process
- Discuss trade-offs
- Use concrete examples
- Ask clarifying questions

**Most Important:** Demonstrate that you can:
1. Solve real problems
2. Make pragmatic decisions
3. Communicate effectively
4. Learn and adapt quickly

---

*End of Guide*
