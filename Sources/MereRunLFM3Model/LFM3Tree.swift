import Foundation
import MereRunTensor
import MLX

/// Row zero is the already emitted anchor. Both the attention and short
/// convolution masks are derived from the same parent links used at commit.
struct LFM3Tree {
    let tokens: [Int]
    let parents: [Int]
    let paths: [[Int]]

    init(_ proposal: DFlash2TreeProposal) {
        self.tokens = proposal.tokens
        self.parents = proposal.parents
        var paths = [[0]]
        for row in parents.indices.dropFirst() {
            paths.append(paths[parents[row]] + [row])
        }
        self.paths = paths
    }

    init(anchor: Int) {
        tokens = [anchor]
        parents = [-1]
        paths = [[0]]
    }

    var depths: [Int] { paths.map { $0.count - 1 } }

    /// Indices into [previous six gated inputs, uncommitted inputs]. The
    /// learned convolution uses oldest-to-newest ordering including self.
    var convolutionRows: [Int] {
        paths.flatMap { path in
            let prefix = max(0, 7 - path.count)
            return Array((6 - prefix)..<6) + path.suffix(7).map { $0 + 6 }
        }
    }

    func visibility(prefix: Int, window: Int? = nil) -> [Bool] {
        let width = prefix + paths.count
        var visible = Array(repeating: false, count: paths.count * width)
        for (row, path) in paths.enumerated() {
            let start = max(0, prefix + path.count - (window ?? width))
            let base = row * width
            if start < prefix {
                for column in start..<prefix { visible[base + column] = true }
            }
            for ancestor in path.dropFirst(max(0, start - prefix)) {
                visible[base + prefix + ancestor] = true
            }
        }
        return visible
    }

    struct Result: Equatable {
        let committed: [Int]
        let following: Int?
    }

    /// Deterministic proposals. Drawing once from the target and descending
    /// when that draw is a child is equivalent to trying point-mass proposals
    /// without replacement and sampling the residual on rejection. No random
    /// draws are spent on siblings. The first miss is the next confirmed root.
    func walk(choose: (Int) throws -> Int, emit: (Int) throws -> Bool) rethrows -> Result {
        var row = 0
        while true {
            let token = try choose(row)
            let child = tokens.indices.dropFirst(row + 1).first { parents[$0] == row && tokens[$0] == token }
            let more = try emit(token)
            guard more, let child else {
                return Result(committed: paths[child ?? row], following: more ? token : nil)
            }
            row = child
        }
    }
}

/// Build each mask once per pass, shared across all layers. A sliding layer
/// retains just the prefix columns that at least one query can use.
struct LFM3Layout {
    typealias Mask = MLXFast.ScaledDotProductAttentionMaskMode
    let count: Int
    let offset: Int
    let positions: MLXArray?
    let convolution: MLXArray?
    let fullMask: Mask
    let slidingMask: Mask

    init(offset: Int, count: Int, tree: LFM3Tree?) {
        self.count = count
        self.offset = offset
        let local = min(offset, 255)
        if let tree, count > 1 {
            positions = MLXArray(tree.depths.map { $0 + offset })
            convolution = MLXArray(tree.convolutionRows, [count, 7])
            let path = MLXArray(tree.visibility(prefix: 0), [count, count])
            let committed = MLXArray.ones([count, offset], dtype: .bool)
            fullMask = .array(concatenated([committed, path], axis: -1))
            slidingMask = .array(MLXArray(tree.visibility(prefix: local, window: 256), [count, local + count]))
        } else {
            positions = nil
            convolution = nil
            fullMask = count == 1 ? .none : .causal
            if local + count <= 256 {
                slidingMask = fullMask
            } else {
                let q = MLXArray(local..<(local + count)).reshaped(count, 1)
                let k = MLXArray(0..<(local + count)).reshaped(1, -1)
                slidingMask = .array((k .<= q) .&& (k .> (q - 256)))
            }
        }
    }
}
