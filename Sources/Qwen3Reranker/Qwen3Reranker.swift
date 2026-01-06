// Qwen3Reranker - Swift Package for Qwen3-Reranker-0.6B
// A cross-encoder reranker model for semantic search and relevance scoring

import Foundation
import MLX
import MLXNN
import Tokenizers

// MARK: - Public API

/// Qwen3-Reranker Engine for 4-bit quantized inference on Apple Silicon
@MainActor
public class Qwen3RerankerEngine: ObservableObject {
    
    @Published public var isModelLoaded = false
    @Published public var isLoading = false
    @Published public var errorMessage: String?
    @Published public var memoryUsageMB: Double = 0
    @Published public var loadedPath: String?
    
    private var model: RerankerModel?
    private var tokenizer: (any Tokenizer)?
    
    /// Default instruction for reranking (official recommendation)
    public static let defaultInstruction = "Given a web search query, retrieve relevant passages that answer the query"
    
    public init() {}
    
    // MARK: - Public Methods
    
    /// Load model from a local directory
    /// - Parameter modelPath: Path to the model directory containing safetensors and tokenizer files
    public func loadModel(from modelPath: URL) async throws {
        guard !isLoading else { return }
        isLoading = true
        errorMessage = nil
        
        defer { isLoading = false }
        
        let fileManager = FileManager.default
        
        guard fileManager.fileExists(atPath: modelPath.path) else {
            throw Qwen3RerankerError.modelNotFound(path: modelPath.path)
        }
        
        // Load tokenizer
        tokenizer = try await AutoTokenizer.from(modelFolder: modelPath)
        
        // Initialize model architecture
        let config = Qwen3Config()
        let reranker = RerankerModel(config: config)
        
        // Load weights
        let contents = try fileManager.contentsOfDirectory(at: modelPath, includingPropertiesForKeys: nil)
        let safetensors = contents.filter { $0.pathExtension.lowercased() == "safetensors" }
        
        guard !safetensors.isEmpty else {
            throw Qwen3RerankerError.weightsNotFound
        }
        
        var allWeights = [String: MLXArray]()
        for weightURL in safetensors {
            let shard = try MLX.loadArrays(url: weightURL)
            for (k, v) in shard {
                allWeights[k] = v
            }
        }
        
        // Map HuggingFace keys to Swift module keys
        let mappedWeights = mapHFKeys(allWeights)
        let parameters = unflatten(mappedWeights)
        
        reranker.update(parameters: parameters)
        
        self.model = reranker
        self.isModelLoaded = true
        self.memoryUsageMB = Double(allWeights.count) * 0.5 // Approximate
        self.loadedPath = modelPath.path
    }
    
    /// Load model from Bundle or Documents directory
    /// - Parameter folderName: Name of the model folder (default: "Qwen3-Reranker-0.6B-mlx-4Bit")
    public func loadModel(folderName: String = "Qwen3-Reranker-0.6B-mlx-4Bit") async throws {
        let fileManager = FileManager.default
        var modelDir: URL?
        
        // Try Bundle first
        if let bundlePath = Bundle.main.url(forResource: folderName, withExtension: nil) {
            modelDir = bundlePath
        } else {
            // Try Documents directory
            let docs = fileManager.urls(for: .documentDirectory, in: .userDomainMask)[0]
            let docPath = docs.appendingPathComponent(folderName)
            if fileManager.fileExists(atPath: docPath.path) {
                modelDir = docPath
            }
        }
        
        guard let finalPath = modelDir else {
            throw Qwen3RerankerError.modelNotFound(path: folderName)
        }
        
        try await loadModel(from: finalPath)
    }
    
    /// Calculate relevance score between query and document
    /// - Parameters:
    ///   - query: The search query
    ///   - document: The document to score
    ///   - instruction: Custom instruction (optional, defaults to official recommendation)
    /// - Returns: Relevance score between 0 and 1
    public func score(query: String, document: String, instruction: String? = nil) async throws -> Float {
        guard let model = model, let tokenizer = tokenizer else {
            throw Qwen3RerankerError.modelNotLoaded
        }
        
        let task = instruction ?? Self.defaultInstruction
        
        // Build prompt using official format
        let prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        let content = "<Instruct>: \(task)\n<Query>: \(query)\n<Document>: \(document)<|im_end|>\n"
        let suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        
        let prefixTokens = tokenizer.encode(text: prefix)
        let contentTokens = tokenizer.encode(text: content)
        let suffixTokens = tokenizer.encode(text: suffix)
        
        let tokens = prefixTokens + contentTokens + suffixTokens
        let x = MLXArray(tokens).reshaped(1, -1)
        
        // Inference
        let s = x.dim(1)
        let mask = MLXArray.zeros([1, 1, s, s])
        let logits = model(x, mask: mask)
        
        // Extract yes/no logits
        let idYes = tokenizer.convertTokenToId("yes") ?? 5367
        let idNo = tokenizer.convertTokenToId("no") ?? 1904
        
        let rawLogits = logits.asArray(Float.self)
        
        guard idYes < rawLogits.count, idNo < rawLogits.count else {
            return 0.5
        }
        
        let logitYes = rawLogits[idYes]
        let logitNo = rawLogits[idNo]
        
        // Compute softmax probability
        let maxL = max(logitYes, logitNo)
        let expYes = exp(logitYes - maxL)
        let expNo = exp(logitNo - maxL)
        let probYes = expYes / (expYes + expNo)
        
        return probYes.isNaN || probYes.isInfinite ? 0.0 : probYes
    }
    
    /// Batch score multiple query-document pairs
    /// - Parameters:
    ///   - pairs: Array of (query, document) tuples
    ///   - instruction: Custom instruction (optional)
    /// - Returns: Array of relevance scores
    public func batchScore(pairs: [(query: String, document: String)], instruction: String? = nil) async throws -> [Float] {
        var scores = [Float]()
        for pair in pairs {
            let s = try await score(query: pair.query, document: pair.document, instruction: instruction)
            scores.append(s)
        }
        return scores
    }
    
    /// Unload model and release memory
    public func unloadModel() {
        model = nil
        tokenizer = nil
        isModelLoaded = false
        memoryUsageMB = 0
        loadedPath = nil
        errorMessage = nil
    }
}

// MARK: - Errors

public enum Qwen3RerankerError: Error, LocalizedError {
    case modelNotFound(path: String)
    case weightsNotFound
    case modelNotLoaded
    case tokenizationFailed
    
    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let path):
            return "Model not found at path: \(path)"
        case .weightsNotFound:
            return "No .safetensors weight files found in model directory"
        case .modelNotLoaded:
            return "Model not loaded. Call loadModel() first."
        case .tokenizationFailed:
            return "Failed to tokenize input"
        }
    }
}

// MARK: - Model Components (Internal)

struct Qwen3Config {
    let hiddenSize = 1024
    let numHiddenLayers = 28
    let intermediateSize = 3072
    let numAttentionHeadsQ = 16
    let numAttentionHeadsKV = 8
    let headDim = 128
    let vocabSize = 151936
}

class QuantizedEmbedding: Module {
    @ModuleInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "scales") var scales: MLXArray
    @ModuleInfo(key: "biases") var biases: MLXArray
    
    override init() {
        _weight.wrappedValue = MLXArray.zeros([151936, 128])
        _scales.wrappedValue = MLXArray.zeros([151936, 16])
        _biases.wrappedValue = MLXArray.zeros([151936, 16])
        super.init()
    }
    
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let n = x.dim(0)
        let s = x.dim(1)
        let flatX = x.flattened()
        let w = weight[flatX]
        let sc = scales[flatX]
        let b = biases[flatX]
        
        let numRows = w.dim(0)
        let wUint = w.asType(.uint32)
        var parts = [MLXArray]()
        for i in 0..<8 {
            parts.append((wUint >> (i * 4)) & 0x0F)
        }
        let unpacked = stacked(parts, axis: -1).reshaped(numRows, 16, 64)
        let dequantized = unpacked.asType(.float32) * sc.reshaped(numRows, 16, 1) + b.reshaped(numRows, 16, 1)
        
        return dequantized.reshaped(n, s, 1024)
    }
    
    var fullWeight: MLXArray {
        let wUint = weight.asType(.uint32)
        var parts = [MLXArray]()
        for i in 0..<8 {
            parts.append((wUint >> (i * 4)) & 0x0F)
        }
        let unpacked = stacked(parts, axis: -1).reshaped(weight.dim(0), 16, 64)
        return (unpacked.asType(.float32) * scales.reshaped(weight.dim(0), 16, 1) + biases.reshaped(weight.dim(0), 16, 1)).reshaped(weight.dim(0), 1024)
    }
}

class QuantizedLinear: Module {
    @ModuleInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "scales") var scales: MLXArray
    @ModuleInfo(key: "biases") var biases: MLXArray
    
    let outFeatures: Int
    let inFeatures: Int
    
    init(inFeatures: Int, outFeatures: Int) {
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self._weight.wrappedValue = MLXArray.zeros([outFeatures, inFeatures / 8])
        self._scales.wrappedValue = MLXArray.zeros([outFeatures, 1])
        self._biases.wrappedValue = MLXArray.zeros([outFeatures, 1])
        super.init()
    }
    
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let shape = x.shape
        let xFlat = x.reshaped(-1, inFeatures)
        
        let gs = inFeatures / scales.dim(-1)
        
        let wUint = weight.asType(.uint32)
        var parts = [MLXArray]()
        for i in 0..<8 {
            parts.append((wUint >> (i * 4)) & 0x0F)
        }
        let unpacked = stacked(parts, axis: -1).reshaped(outFeatures, inFeatures / gs, gs)
        let wDequant = (unpacked.asType(.float32) * scales.reshaped(outFeatures, inFeatures / gs, 1)
                        + biases.reshaped(outFeatures, inFeatures / gs, 1)).reshaped(outFeatures, inFeatures)
        
        let out = matmul(xFlat, wDequant.transposed())
        var newShape = shape
        newShape[newShape.count - 1] = outFeatures
        return out.reshaped(newShape)
    }
}

class RerankerModel: Module {
    let embedTokens: QuantizedEmbedding
    let layers: [TransformerLayer]
    let norm: RMSNorm
    
    init(config: Qwen3Config) {
        self.embedTokens = QuantizedEmbedding()
        self.layers = (0..<config.numHiddenLayers).map { _ in TransformerLayer(config: config) }
        self.norm = RMSNorm(dimensions: config.hiddenSize)
        super.init()
    }
    
    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        var h = embedTokens(x)
        for layer in layers {
            h = layer(h, mask: mask)
        }
        h = norm(h)
        let lastHidden = h[0, -1]
        return matmul(lastHidden.reshaped(1, -1), embedTokens.fullWeight.transposed())
    }
}

class TransformerLayer: Module {
    let attention: Attention
    let mlp: MLP
    let inputLayernorm: RMSNorm
    let postAttentionLayernorm: RMSNorm
    
    init(config: Qwen3Config) {
        self.attention = Attention(config: config)
        self.mlp = MLP(config: config)
        self.inputLayernorm = RMSNorm(dimensions: config.hiddenSize)
        self.postAttentionLayernorm = RMSNorm(dimensions: config.hiddenSize)
        super.init()
    }
    
    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let r = attention(inputLayernorm(x), mask: mask)
        let h = x + r
        return h + mlp(postAttentionLayernorm(h))
    }
}

class MLP: Module {
    let gateProj: QuantizedLinear
    let upProj: QuantizedLinear
    let downProj: QuantizedLinear
    
    init(config: Qwen3Config) {
        self.gateProj = QuantizedLinear(inFeatures: config.hiddenSize, outFeatures: config.intermediateSize)
        self.upProj = QuantizedLinear(inFeatures: config.hiddenSize, outFeatures: config.intermediateSize)
        self.downProj = QuantizedLinear(inFeatures: config.intermediateSize, outFeatures: config.hiddenSize)
        super.init()
    }
    
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        return downProj(silu(gateProj(x)) * upProj(x))
    }
}

class Attention: Module {
    let qProj: QuantizedLinear
    let kProj: QuantizedLinear
    let vProj: QuantizedLinear
    let oProj: QuantizedLinear
    let qNorm: RMSNorm
    let kNorm: RMSNorm
    let nHeadsQ: Int
    let nHeadsKV: Int
    let headDim: Int
    
    init(config: Qwen3Config) {
        nHeadsQ = config.numAttentionHeadsQ
        nHeadsKV = config.numAttentionHeadsKV
        headDim = config.headDim
        
        qProj = QuantizedLinear(inFeatures: config.hiddenSize, outFeatures: nHeadsQ * headDim)
        kProj = QuantizedLinear(inFeatures: config.hiddenSize, outFeatures: nHeadsKV * headDim)
        vProj = QuantizedLinear(inFeatures: config.hiddenSize, outFeatures: nHeadsKV * headDim)
        oProj = QuantizedLinear(inFeatures: nHeadsQ * headDim, outFeatures: config.hiddenSize)
        
        qNorm = RMSNorm(dimensions: headDim)
        kNorm = RMSNorm(dimensions: headDim)
        super.init()
    }
    
    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let (b, s, _) = (x.dim(0), x.dim(1), x.dim(2))
        let factor = nHeadsQ / nHeadsKV
        
        var q = qProj(x).reshaped(b, s, nHeadsQ, headDim)
        var k = kProj(x).reshaped(b, s, nHeadsKV, headDim)
        var v = vProj(x).reshaped(b, s, nHeadsKV, headDim)
        
        q = qNorm(q).transposed(0, 2, 1, 3)
        k = kNorm(k).transposed(0, 2, 1, 3)
        v = v.transposed(0, 2, 1, 3)
        
        let q5d = q.reshaped(b, nHeadsKV, factor, s, headDim)
        let k5d = k.reshaped(b, nHeadsKV, 1, s, headDim)
        let v5d = v.reshaped(b, nHeadsKV, 1, s, headDim)
        
        var scores = matmul(q5d.asType(.float32), k5d.asType(.float32).transposed(0, 1, 2, 4, 3)) * (1.0 / sqrt(Float(headDim)))
        scores = scores + mask.reshaped(b, 1, 1, s, s).asType(.float32)
        scores = softmax(scores, axis: -1).asType(.float32)
        
        let out = matmul(scores, v5d.asType(.float32)).reshaped(b, s, -1)
        return oProj(out.asType(q.dtype))
    }
}

// MARK: - Weight Mapping Utilities

extension Qwen3RerankerEngine {
    
    func mapHFKeys(_ data: [String: MLXArray]) -> [String: MLXArray] {
        var mapped = [String: MLXArray]()
        for (key, value) in data {
            var newKey = key
            
            if newKey.hasPrefix("model.") {
                newKey = String(newKey.dropFirst(6))
            }
            
            let replacements = [
                "self_attn": "attention",
                "input_layernorm": "inputLayernorm",
                "post_attention_layernorm": "postAttentionLayernorm",
                "gate_proj": "gateProj",
                "up_proj": "upProj",
                "down_proj": "downProj",
                "q_proj": "qProj",
                "k_proj": "kProj",
                "v_proj": "vProj",
                "o_proj": "oProj",
                "q_norm": "qNorm",
                "k_norm": "kNorm",
                "embed_tokens": "embedTokens"
            ]
            
            for (old, new) in replacements {
                newKey = newKey.replacingOccurrences(of: old, with: new)
            }
            
            mapped[newKey] = value
        }
        return mapped
    }
    
    func unflatten(_ flattened: [String: MLXArray]) -> ModuleParameters {
        func recursiveUnflatten(_ data: [String: MLXArray]) -> [String: NestedItem<String, MLXArray>] {
            var result = [String: NestedItem<String, MLXArray>]()
            
            let groups = Dictionary(grouping: data.keys) { key -> String in
                let parts = key.split(separator: ".", maxSplits: 1)
                return String(parts[0])
            }
            
            for (groupName, keys) in groups {
                if keys.count == 1 && !keys[0].contains(".") {
                    if let val = data[keys[0]] {
                        result[groupName] = .value(val)
                    }
                } else {
                    var subFlattened = [String: MLXArray]()
                    for key in keys {
                        let parts = key.split(separator: ".", maxSplits: 1)
                        if parts.count > 1 {
                            subFlattened[String(parts[1])] = data[key]
                        }
                    }
                    let subResult = recursiveUnflatten(subFlattened)
                    
                    let allNumeric = subResult.keys.allSatisfy { Int($0) != nil }
                    if allNumeric && !subResult.isEmpty {
                        let sortedKeys = subResult.keys.sorted { Int($0)! < Int($1)! }
                        let arrayItems = sortedKeys.compactMap { subResult[$0] }
                        result[groupName] = .array(arrayItems)
                    } else {
                        result[groupName] = .dictionary(subResult)
                    }
                }
            }
            return result
        }
        
        return ModuleParameters(values: recursiveUnflatten(flattened))
    }
}
