import { describe, expect, it } from 'vitest'

import { histogram, niceStep } from './histogram'

describe('niceStep', () => {
  it('rounds up to 1, 2, 2.5 or 5 times a power of ten', () => {
    expect(niceStep(0.13)).toBeCloseTo(0.2)
    expect(niceStep(0.2)).toBeCloseTo(0.2)
    expect(niceStep(2.1)).toBeCloseTo(2.5)
    expect(niceStep(3)).toBe(5)
    expect(niceStep(7)).toBe(10)
    expect(niceStep(40)).toBe(50)
    expect(() => niceStep(0)).toThrow(RangeError)
  })
})

describe('histogram', () => {
  it('counts every value once in bins aligned to zero', () => {
    // range -0.5..2.9 over 4 bins -> raw step 0.85 -> nice step 1, edges -1, 0, 1, 2, 3
    const bins = histogram([-0.5, 0, 0.4, 1, 2.9], 4)
    expect(bins.map((b) => [b.x0, b.x1])).toEqual([[-1, 0], [0, 1], [1, 2], [2, 3]])
    expect(bins.map((b) => b.count)).toEqual([1, 2, 1, 1])
  })

  it('puts a value on an edge into the bin above it', () => {
    const bins = histogram([0, 1, 2], 2)
    expect(bins.map((b) => [b.x0, b.count])).toEqual([[0, 1], [1, 1], [2, 1]])
    expect(bins.reduce((s, b) => s + b.count, 0)).toBe(3)
  })

  it('handles constant and empty input', () => {
    expect(histogram([])).toEqual([])
    const same = histogram([1.5, 1.5, 1.5])
    expect(same).toHaveLength(1)
    expect(same[0]?.count).toBe(3)
    expect(histogram([0, 0])[0]?.count).toBe(2)
  })

  it('rejects an invalid bin count', () => {
    expect(() => histogram([1, 2], 0)).toThrow(RangeError)
  })
})
