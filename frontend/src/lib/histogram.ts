// Equal-width histogram with "nice" bin edges (multiples of 1, 2, 2.5 or 5 x 10^k).

export interface Bin {
  /** Inclusive lower edge. */
  x0: number
  /** Exclusive upper edge (the last bin also holds its upper edge). */
  x1: number
  count: number
}

/** Smallest "nice" step (1, 2, 2.5, 5 x 10^k) that is >= `raw`. */
export function niceStep(raw: number): number {
  if (!(raw > 0) || !Number.isFinite(raw)) throw new RangeError('step must be a positive finite number')
  const power = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw * (1 - 1e-12))
  return step ?? 10 * power
}

/**
 * Count `values` in about `targetBins` equal-width bins. Edges are multiples of the step,
 * so 0 is always an edge: a bin never mixes savings with losses.
 */
export function histogram(values: readonly number[], targetBins = 20): Bin[] {
  if (values.length === 0) return []
  if (!Number.isInteger(targetBins) || targetBins < 1) throw new RangeError('targetBins must be a positive integer')
  const min = Math.min(...values)
  const max = Math.max(...values)
  const step = niceStep(max > min ? (max - min) / targetBins : Math.abs(min) / 10 || 1)
  const start = Math.floor(min / step) * step
  const n = Math.max(1, Math.floor((max - start) / step) + 1)
  const bins: Bin[] = Array.from({ length: n }, (_, i) => ({ x0: start + i * step, x1: start + (i + 1) * step, count: 0 }))
  for (const v of values) {
    const i = Math.min(n - 1, Math.floor((v - start) / step))
    const bin = bins[i]
    if (bin) bin.count += 1
  }
  return bins
}
