#if os(macOS) && arch(arm64)
import Foundation
import Metal

/// Complete GPU-resident mutable state snapshot of a QwenMetalDecoder session at `tokenCount`.
/// Used both for prefix KV/recurrent caching and for cooperative multi-client context switching.
package final class QwenMetalStateSnapshot {
    let tokens: [Int]
    let kvPrecision: NativeKVCachePrecision
    let useQSA: Bool
    let ropeDelta: Int
    let hasMultimodalPositions: Bool
    let kvSlices: [MTLBuffer]
    let qsaRawKSlices: [MTLBuffer]
    let qsaCompKSlices: [MTLBuffer]
    let allPositionsSlice: MTLBuffer?
    let deltaActiveSlots: [MTLBuffer]
    let linearConvSlices: [MTLBuffer]
    let pleConvSlice: MTLBuffer?
    let draftKVSlices: [MTLBuffer]
    let anchorToken: Int?
    let draftOutput: [UInt32]?
    let draftConfidence: [Float]?
    let byteCount: Int

    var tokenCount: Int { tokens.count }

    private static let deltaSlotBytes = 4096 * 128 * 4
    private static let convRowBytes = 8192 * 4
    private static let pleConvBytes = 32 * 8192 * 4
    private static let draftFullBytes = 2056 * 256 * 4

    init(
        tokens: [Int],
        kvPrecision: NativeKVCachePrecision,
        useQSA: Bool,
        ropeDelta: Int,
        hasMultimodalPositions: Bool,
        plan: QwenMetalPlan,
        draft: QwenMetalDraft?,
        queue: MTLCommandQueue,
        anchorToken: Int? = nil,
        captureDraftProposals: Bool = false
    ) throws {
        guard !tokens.isEmpty else {
            throw NativeMetalFailure("Cannot capture empty decoder state snapshot.")
        }
        let n = tokens.count
        let gpu = plan.weights.device
        let kvBytes = n * kvPrecision.bytesPerToken
        let qsaRawBytes = n * 256
        let qsaCompBytes = (n / 4) * 256
        let convLiveSlots = min(n, 4)
        let convCopyBytes = convLiveSlots * Self.convRowBytes
        let draftBytes = n < 2056 ? (n * 1024) : Self.draftFullBytes

        var totalBytes = 0
        var kvSlices: [MTLBuffer] = []
        kvSlices.reserveCapacity(plan.kvCaches.count)
        for _ in plan.kvCaches {
            let buf = try QwenMetalPlan.allocateBytes(gpu, kvBytes)
            kvSlices.append(buf)
            totalBytes += kvBytes
        }

        var qsaRawKSlices: [MTLBuffer] = []
        var qsaCompKSlices: [MTLBuffer] = []
        var allPositionsSlice: MTLBuffer?
        if useQSA {
            qsaRawKSlices.reserveCapacity(plan.qsaRawKCaches.count)
            qsaCompKSlices.reserveCapacity(plan.qsaCompKCaches.count)
            for _ in plan.qsaRawKCaches {
                let rawBuf = try QwenMetalPlan.allocateBytes(gpu, qsaRawBytes)
                qsaRawKSlices.append(rawBuf)
                totalBytes += qsaRawBytes
                let compBuf = try QwenMetalPlan.allocateBytes(gpu, max(16, qsaCompBytes))
                qsaCompKSlices.append(compBuf)
                totalBytes += max(16, qsaCompBytes)
            }
            if hasMultimodalPositions {
                let posBytes = n * 16
                allPositionsSlice = try QwenMetalPlan.allocateBytes(gpu, posBytes)
                totalBytes += posBytes
            }
        }

        var deltaSlots: [MTLBuffer] = []
        deltaSlots.reserveCapacity(plan.deltaStates.count)
        for _ in plan.deltaStates {
            let buf = try QwenMetalPlan.allocateBytes(gpu, Self.deltaSlotBytes)
            deltaSlots.append(buf)
            totalBytes += Self.deltaSlotBytes
        }

        var linearConvs: [MTLBuffer] = []
        linearConvs.reserveCapacity(plan.linearConvHistories.count)
        for _ in plan.linearConvHistories {
            let buf = try QwenMetalPlan.allocateBytes(gpu, convCopyBytes)
            linearConvs.append(buf)
            totalBytes += convCopyBytes
        }

        let pleSlice: MTLBuffer?
        if plan.pleConvHistory != nil {
            pleSlice = try QwenMetalPlan.allocateBytes(gpu, Self.pleConvBytes)
            totalBytes += Self.pleConvBytes
        } else {
            pleSlice = nil
        }

        var draftSlices: [MTLBuffer] = []
        if let draft {
            draftSlices.reserveCapacity(draft.kvCaches.count)
            for _ in draft.kvCaches {
                let buf = try QwenMetalPlan.allocateBytes(gpu, draftBytes)
                draftSlices.append(buf)
                totalBytes += draftBytes
            }
        }

        guard let cmd = queue.makeCommandBuffer(), let blit = cmd.makeBlitCommandEncoder() else {
            throw NativeMetalFailure("Cannot create blit command encoder for state snapshot.")
        }
        for (src, dst) in zip(plan.kvCaches, kvSlices) {
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: kvBytes)
        }
        if useQSA {
            for (src, dst) in zip(plan.qsaRawKCaches, qsaRawKSlices) {
                blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: qsaRawBytes)
            }
            if qsaCompBytes > 0 {
                for (src, dst) in zip(plan.qsaCompKCaches, qsaCompKSlices) {
                    blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: qsaCompBytes)
                }
            }
            if let posDst = allPositionsSlice {
                blit.copy(from: plan.allPositions, sourceOffset: 0, to: posDst, destinationOffset: 0, size: n * 16)
            }
        }
        let activeDeltaOffset = ((n - 1) % 9) * Self.deltaSlotBytes
        for (src, dst) in zip(plan.deltaStates, deltaSlots) {
            blit.copy(from: src, sourceOffset: activeDeltaOffset, to: dst, destinationOffset: 0, size: Self.deltaSlotBytes)
        }
        for (src, dst) in zip(plan.linearConvHistories, linearConvs) {
            for k in 0..<convLiveSlots {
                let ringSlot = (n - 1 - k) % 32
                blit.copy(from: src, sourceOffset: ringSlot * Self.convRowBytes,
                          to: dst, destinationOffset: k * Self.convRowBytes, size: Self.convRowBytes)
            }
        }
        if let pleSrc = plan.pleConvHistory, let pleDst = pleSlice {
            blit.copy(from: pleSrc, sourceOffset: 0, to: pleDst, destinationOffset: 0, size: Self.pleConvBytes)
        }
        if let draft {
            for (src, dst) in zip(draft.kvCaches, draftSlices) {
                blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: draftBytes)
            }
        }
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else {
            throw NativeMetalFailure(cmd.error?.localizedDescription ?? "State snapshot blit failed.")
        }

        self.tokens = tokens
        self.kvPrecision = kvPrecision
        self.useQSA = useQSA
        self.ropeDelta = ropeDelta
        self.hasMultimodalPositions = hasMultimodalPositions
        self.kvSlices = kvSlices
        self.qsaRawKSlices = qsaRawKSlices
        self.qsaCompKSlices = qsaCompKSlices
        self.allPositionsSlice = allPositionsSlice
        self.deltaActiveSlots = deltaSlots
        self.linearConvSlices = linearConvs
        self.pleConvSlice = pleSlice
        self.draftKVSlices = draftSlices
        self.anchorToken = anchorToken
        if captureDraftProposals, let draft {
            let outPtr = draft.output.contents().assumingMemoryBound(to: UInt32.self)
            let confPtr = draft.confidence.contents().assumingMemoryBound(to: Float.self)
            self.draftOutput = Array(UnsafeBufferPointer(start: outPtr, count: 8))
            self.draftConfidence = Array(UnsafeBufferPointer(start: confPtr, count: 8))
        } else {
            self.draftOutput = nil
            self.draftConfidence = nil
        }
        self.byteCount = totalBytes
    }

    func restore(into plan: QwenMetalPlan, draft: QwenMetalDraft?, queue: MTLCommandQueue) throws {
        let n = tokens.count
        let kvBytes = n * kvPrecision.bytesPerToken
        let qsaRawBytes = n * 256
        let qsaCompBytes = (n / 4) * 256
        let convLiveSlots = min(n, 4)
        let draftBytes = n < 2056 ? (n * 1024) : Self.draftFullBytes

        guard let cmd = queue.makeCommandBuffer(), let blit = cmd.makeBlitCommandEncoder() else {
            throw NativeMetalFailure("Cannot create blit command encoder for state restore.")
        }
        for (src, dst) in zip(kvSlices, plan.kvCaches) {
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: kvBytes)
        }
        if useQSA {
            for (src, dst) in zip(qsaRawKSlices, plan.qsaRawKCaches) {
                blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: qsaRawBytes)
            }
            if qsaCompBytes > 0 {
                for (src, dst) in zip(qsaCompKSlices, plan.qsaCompKCaches) {
                    blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: qsaCompBytes)
                }
            }
            if let posSrc = allPositionsSlice {
                blit.copy(from: posSrc, sourceOffset: 0, to: plan.allPositions, destinationOffset: 0, size: n * 16)
            }
        }
        let activeDeltaOffset = ((n - 1) % 9) * Self.deltaSlotBytes
        for (src, dst) in zip(deltaActiveSlots, plan.deltaStates) {
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: activeDeltaOffset, size: Self.deltaSlotBytes)
        }
        for (src, dst) in zip(linearConvSlices, plan.linearConvHistories) {
            for k in 0..<convLiveSlots {
                let ringSlot = (n - 1 - k) % 32
                blit.copy(from: src, sourceOffset: k * Self.convRowBytes,
                          to: dst, destinationOffset: ringSlot * Self.convRowBytes, size: Self.convRowBytes)
            }
        }
        if let pleSrc = pleConvSlice, let pleDst = plan.pleConvHistory {
            blit.copy(from: pleSrc, sourceOffset: 0, to: pleDst, destinationOffset: 0, size: Self.pleConvBytes)
        }
        if let draft, draftKVSlices.count == draft.kvCaches.count {
            for (src, dst) in zip(draftKVSlices, draft.kvCaches) {
                blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: draftBytes)
            }
        }
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else {
            throw NativeMetalFailure(cmd.error?.localizedDescription ?? "State restore blit failed.")
        }
        if let draft, let draftOutput, let draftConfidence {
            let outPtr = draft.output.contents().assumingMemoryBound(to: UInt32.self)
            let confPtr = draft.confidence.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<8 {
                outPtr[i] = draftOutput[i]
                confPtr[i] = draftConfidence[i]
            }
        }
    }
}

/// Bounded LRU prefix cache holding GPU state snapshots for fast multi-turn and system-prompt reuse.
package final class QwenMetalPrefixCache {
    private struct Entry {
        let snapshot: QwenMetalStateSnapshot
        let loraKey: String?
        var lastAccess: UInt64
    }

    private let maxEntries: Int
    private let maxBytes: Int
    private var entries: [Entry] = []
    private var clock: UInt64 = 0

    package init(maxEntries: Int = 4, maxBytes: Int = 512 * 1024 * 1024) {
        self.maxEntries = max(1, maxEntries)
        self.maxBytes = max(64 * 1024 * 1024, maxBytes)
    }

    package var count: Int { entries.count }
    package var storedTokens: Int { entries.reduce(0) { $0 + $1.snapshot.tokenCount } }
    package var storedBytes: Int { entries.reduce(0) { $0 + $1.snapshot.byteCount } }

    package func lookup(
        tokens: [Int],
        kvPrecision: NativeKVCachePrecision,
        needsQSA: Bool,
        loraKey: String?,
        allowExact: Bool
    ) -> QwenMetalStateSnapshot? {
        var bestIdx: Int?
        var bestLen = 0
        for (idx, entry) in entries.enumerated() {
            let snap = entry.snapshot
            guard snap.kvPrecision == kvPrecision, entry.loraKey == loraKey,
                  !snap.hasMultimodalPositions, snap.ropeDelta == 0 else { continue }
            if needsQSA && !snap.useQSA { continue }
            let n = snap.tokenCount
            guard allowExact ? (n <= tokens.count) : (n < tokens.count),
                  n > bestLen, tokens.starts(with: snap.tokens) else { continue }
            bestLen = n
            bestIdx = idx
        }
        guard let bestIdx else { return nil }
        clock += 1
        entries[bestIdx].lastAccess = clock
        return entries[bestIdx].snapshot
    }

    package func store(_ snapshot: QwenMetalStateSnapshot, loraKey: String?) {
        guard !snapshot.hasMultimodalPositions, snapshot.ropeDelta == 0,
              snapshot.byteCount <= maxBytes else { return }
        clock += 1
        if let existing = entries.firstIndex(where: {
            $0.loraKey == loraKey && $0.snapshot.kvPrecision == snapshot.kvPrecision
                && $0.snapshot.useQSA == snapshot.useQSA && $0.snapshot.tokens == snapshot.tokens
        }) {
            entries[existing] = Entry(snapshot: snapshot, loraKey: loraKey, lastAccess: clock)
            return
        }
        entries.append(Entry(snapshot: snapshot, loraKey: loraKey, lastAccess: clock))
        evictIfNeeded()
    }

    package func clear() {
        entries.removeAll(keepingCapacity: false)
    }

    private func evictIfNeeded() {
        while entries.count > maxEntries || storedBytes > maxBytes {
            guard let victim = entries.indices.min(by: { entries[$0].lastAccess < entries[$1].lastAccess }) else {
                break
            }
            entries.remove(at: victim)
        }
    }
}
#endif
