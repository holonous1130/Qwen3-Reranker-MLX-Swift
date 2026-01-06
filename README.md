# Qwen3-Reranker Swift Package

A Swift package for running Qwen3-Reranker-0.6B on Apple Silicon devices with 4-bit quantization.

## Features

- 🚀 **Optimized for Apple Silicon** - Uses MLX for efficient inference
- 📦 **4-bit Quantization** - Reduced memory footprint (~440MB)
- 🔧 **Easy Integration** - Simple Swift API
- 📱 **iOS & macOS Support** - Works on iPhone, iPad, and Mac

## Requirements

- iOS 16.0+ / macOS 13.0+
- Xcode 15.0+
- Swift 5.9+
- Apple Silicon device (M1/M2/M3 or A14+)

## Installation

### Swift Package Manager

Add this package to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/yourusername/Qwen3Reranker.git", from: "1.0.0")
]
```

Or in Xcode: File → Add Package Dependencies → Enter the repository URL.

## Usage

### Basic Usage

```swift
import Qwen3Reranker

// Create engine instance
let reranker = Qwen3RerankerEngine()

// Load model (from Bundle or Documents)
try await reranker.loadModel(folderName: "Qwen3-Reranker-0.6B-mlx-4Bit")

// Score a query-document pair
let score = try await reranker.score(
    query: "What is the capital of France?",
    document: "Paris is the capital and largest city of France."
)

print("Relevance score: \(score)") // Output: ~0.99
```

### Custom Instruction

```swift
let score = try await reranker.score(
    query: "Find documents about machine learning",
    document: "Deep learning is a subset of machine learning...",
    instruction: "Given a search query, determine if the document is relevant"
)
```

### Batch Scoring

```swift
let pairs = [
    (query: "What is AI?", document: "Artificial intelligence is..."),
    (query: "What is AI?", document: "The weather today is sunny...")
]

let scores = try await reranker.batchScore(pairs: pairs)
// scores[0] will be high, scores[1] will be low
```

### Load from Custom Path

```swift
let modelPath = URL(fileURLWithPath: "/path/to/model")
try await reranker.loadModel(from: modelPath)
```

### Unload Model

```swift
reranker.unloadModel()
```

## Model Files

You need to provide the quantized model files. The expected structure:

```
Qwen3-Reranker-0.6B-mlx-4Bit/
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── config.json
```

You can convert the model using [mlx-lm](https://github.com/ml-explore/mlx-examples):

```bash
pip install mlx-lm
mlx_lm.convert --hf-path Qwen/Qwen3-Reranker-0.6B -q --q-bits 4
```

## API Reference

### Qwen3RerankerEngine

| Property | Type | Description |
|----------|------|-------------|
| `isModelLoaded` | `Bool` | Whether the model is loaded |
| `isLoading` | `Bool` | Whether loading is in progress |
| `errorMessage` | `String?` | Last error message |
| `memoryUsageMB` | `Double` | Estimated memory usage |

| Method | Description |
|--------|-------------|
| `loadModel(from:)` | Load model from URL |
| `loadModel(folderName:)` | Load from Bundle/Documents |
| `score(query:document:instruction:)` | Score a single pair |
| `batchScore(pairs:instruction:)` | Score multiple pairs |
| `unloadModel()` | Release model resources |

## License

MIT License

## Acknowledgments

- [Qwen Team](https://github.com/QwenLM) for the Qwen3-Reranker model
- [MLX Swift](https://github.com/ml-explore/mlx-swift) for the inference framework
