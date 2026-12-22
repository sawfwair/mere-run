#if os(macOS)
import MereRunDecode
import Metal

/// Exact top-k. The kth best of the disjoint group maxima is a lower bound
/// for the kth token. A token outside those k groups cannot win. Compact the
/// remaining contenders using that bound and rank them, breaking ties by ID.
struct LFM3MetalSampling {
    let groups, shortlist, counts, contenders, ids, values, recent: LFM3Buffer

    init(_ device: any MTLDevice) throws {
        groups = try LFM3Buffer(device, bytes: 16 * 500 * 8)
        shortlist = try LFM3Buffer(device, bytes: 16 * 64 * 8)
        counts = try LFM3Buffer(device, bytes: 16 * 4)
        contenders = try LFM3Buffer(device, bytes: 16 * 64 * 256 * 8)
        ids = try LFM3Buffer(device, bytes: 16 * 64 * 4)
        values = try LFM3Buffer(device, bytes: 16 * 64 * 4)
        recent = try LFM3Buffer(device, bytes: 16 * 64 * 4)
    }

    static func width(for config: GenerationConfig) -> Int? {
        guard config.bannedTokens.isEmpty, config.presencePenalty == 0, config.frequencyPenalty == 0,
              (0...64).contains(config.repetitionContextSize) else { return nil }
        if config.temperature == 0 || config.topK == 1 { return 1 }
        guard (1...64).contains(config.topK), !(config.topP > 0 && config.topP < 1),
              config.minP == 0 else { return nil }
        return config.topK
    }

    func penalize(_ pass: LFM3Metal.Pass, logits: LFM3Buffer, config: GenerationConfig,
                  history: ArraySlice<Int>, tree: LFM3Tree) {
        guard let penalty = config.repetitionPenalty, penalty != 1, config.repetitionContextSize > 0 else { return }
        let window = config.repetitionContextSize
        var indices = [UInt32]()
        indices.reserveCapacity(window * tree.paths.count)
        for path in tree.paths {
            let prefix = history.suffix(max(0, window - path.count))
            indices.append(contentsOf: repeatElement(UInt32.max, count: max(0, window - prefix.count - path.count)))
            indices.append(contentsOf: prefix.map(UInt32.init))
            indices.append(contentsOf: path.suffix(window).map { UInt32(tree.tokens[$0]) })
        }
        recent.write(indices)
        pass.call("repetition", [logits, recent], [penalty.bitPattern, UInt32(window)],
                  groups: tree.tokens.count, threads: 64)
    }

    func select(_ pass: LFM3Metal.Pass, logits: LFM3Buffer, rows: Int, vocabulary: Int, k: Int) {
        precondition((1...16).contains(rows) && (1...64).contains(k) && vocabulary.isMultiple(of: 256))
        let blocks = vocabulary / 256
        precondition((k...500).contains(blocks))
        let args = [UInt32(blocks), UInt32(k)]
        pass.call("local_max", [logits, groups], args, groups: blocks, rows: rows)
        pass.call("rank_blocks", [groups, shortlist, counts], args, groups: blocks, rows: rows)
        pass.call("collect_scores", [logits, shortlist, counts, contenders], args, groups: k, rows: rows)
        pass.call("rank_scores", [counts, contenders, ids, values], args, groups: 128, rows: rows)
    }

    func choices(rows: Int, k: Int) throws -> LFM3Sampler.Choices {
        let tokens = ids.read(Int32.self, count: rows * k)
        let logits = values.read(Float.self, count: rows * k)
        guard logits.allSatisfy(\.isFinite) else { throw LFM3Error("non-finite target logits") }
        if k == 1 { return .greedy(tokens.map(Int.init)) }
        return .ranked(ids: tokens, logits: logits, width: k)
    }
}

extension LFM3Metal {
    static let sampling = """
    #include <metal_stdlib>
    using namespace metal;

    struct Score { float value; uint id; };
    // Keep a total order even for corrupt inputs. A NaN must not leave
    // the winning lane unset or let UINT_MAX become a gather index.
    inline Score score(float value, uint id) {
        return {isnan(value) ? INFINITY : value, id};
    }
    inline bool ahead(Score a, Score b) {
        return a.value > b.value || (a.value == b.value && a.id < b.id);
    }

    kernel void repetition(device float *logits, const device uint *history, constant uint *args,
                           uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
        uint n = args[1];
        if (t >= n) return;
        history += row * n;
        uint id = history[t];
        if (id == UINT_MAX) return;
        for (uint i = 0; i < t; ++i) if (history[i] == id) return;
        float coefficient = as_type<float>(args[0]);
        device float& value = logits[row * 128000 + id];
        value = value < 0 ? value * coefficient : value / coefficient;
    }

    kernel void local_max(const device float *logits, device Score *blocks, constant uint2& args,
                          uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        logits += g.y * args.x * 256;
        uint start = g.x * 256 + lane;
        Score best = score(logits[start], start);
        #pragma unroll
        for (uint j = 32; j < 256; j += 32) {
            Score next = score(logits[start + j], start + j);
            if (next.value > best.value) best = next;
        }
        float maximum = simd_max(best.value);
        uint id = simd_min(best.value == maximum ? best.id : UINT_MAX);
        if (lane == 0) blocks[g.y * args.x + g.x] = {maximum, id};
    }

    kernel void rank_blocks(const device Score *blocks, device Score *best, device uint *counts,
                            constant uint2& args, uint2 g [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
        blocks += g.y * args.x;
        Score current = blocks[g.x];
        uint higher = 0;
        for (uint i = lane; i < args.x; i += 32) higher += ahead(blocks[i], current);
        uint rank = simd_sum(higher);
        if (lane == 0 && rank < args.y) best[g.y * args.y + rank] = current;
        if (lane == 0 && g.x == 0) counts[g.y] = 0;
    }

    kernel void collect_scores(const device float *logits, const device Score *best, device atomic_uint *counts,
                               device Score *candidates, constant uint2& args,
                               uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        best += g.y * args.y;
        Score threshold = best[args.y - 1];
        uint start = (best[g.x].id & ~255u) + lane;
        logits += g.y * args.x * 256;
        candidates += g.y * args.y * 256;
        #pragma unroll
        for (uint j = 0; j < 256; j += 32) {
            Score item = score(logits[start + j], start + j);
            uint keep = !ahead(threshold, item);
            uint size = simd_sum(keep), at = simd_prefix_exclusive_sum(keep);
            if (size) {
                uint base = lane == 0 ? atomic_fetch_add_explicit(counts + g.y, size, memory_order_relaxed) : 0;
                base = simd_broadcast_first(base);
                if (keep) candidates[base + at] = item;
            }
        }
    }

    kernel void rank_scores(const device uint *counts, const device Score *candidates,
                            device uint *ids, device float *values, constant uint2& args,
                            uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        uint n = counts[g.y];
        candidates += g.y * args.y * 256;
        for (uint j = g.x; j < n; j += 128) {
            Score current = candidates[j];
            uint higher = 0;
            for (uint i = lane; i < n; i += 32) higher += ahead(candidates[i], current);
            uint rank = simd_sum(higher);
            if (lane == 0 && rank < args.y) {
                ids[g.y * args.y + rank] = current.id;
                values[g.y * args.y + rank] = current.value;
            }
        }
    }
    """
}
#endif
