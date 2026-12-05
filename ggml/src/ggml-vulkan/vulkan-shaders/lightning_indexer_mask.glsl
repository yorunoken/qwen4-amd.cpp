// The mask value of key ik for token t of stream s. An i32 mask holds the visible range [lo, hi) of each token
// instead of a full f16 row. Needs the f16 mask buffer at binding 3 and the indexer push constants.
layout(binding = 3) readonly buffer MBufI { int mask_i[]; };

float li_mask(uint ik, uint t, uint s) {
    const uint o = t * m_nb1 + (s % n_masks) * m_nb3;
    if (mask_range != 0) {
        return int(ik) >= mask_i[o] && int(ik) < mask_i[o + 1] ? 0.0 : uintBitsToFloat(0xff800000u);
    }
    return float(mask[ik + o]);
}
