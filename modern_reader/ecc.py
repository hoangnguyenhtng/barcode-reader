"""Exact vectorized Reed--Solomon operations for barcode error correction.

These operations use the same field, parity matrix and verification rules as the
retained engine. They change execution cost, not the set of valid codewords.
"""
from __future__ import annotations

import numpy as np

from .runtime import ACTIVE_CALL, check_budget


def install(engine) -> None:
    table = engine._GF_MUL_TABLE
    inverses = engine._GF_INV_TABLE

    def syndromes(message, nsym):
        check_budget()
        words = np.asarray(message, dtype=np.uint8)
        parity = engine._get_rs_parity_matrix(len(words), nsym)
        return np.bitwise_xor.reduce(table[parity, words[None, :]], axis=1).tolist()

    def erasure_table(erase_pos, n_tot, n_ecc):
        check_budget()
        erased = tuple(sorted(int(position) for position in erase_pos))
        if len(erased) != n_ecc or len(set(erased)) != n_ecc:
            raise ValueError("erasure table requires n_ecc distinct positions")
        if any(position < 0 or position >= n_tot for position in erased):
            raise ValueError("erasure position outside codeword")
        state = ACTIVE_CALL.get()
        key = (n_tot, n_ecc, erased)
        if state is not None and key in state.erasure_cache:
            state.metrics["erasure_cache_hits"] = state.metrics.get("erasure_cache_hits", 0) + 1
            return state.erasure_cache[key]
        erased_set = set(erased)
        reliable = [position for position in range(n_tot) if position not in erased_set]
        parity = engine._get_rs_parity_matrix(n_tot, n_ecc)
        augmented = parity[:, list(erased) + reliable].copy()
        for column in range(n_ecc):
            check_budget()
            pivots = np.flatnonzero(augmented[column:, column])
            if not len(pivots):
                raise ValueError("singular erasure matrix")
            pivot = column + int(pivots[0])
            if pivot != column:
                augmented[[column, pivot]] = augmented[[pivot, column]]
            augmented[column] = table[inverses[augmented[column, column]], augmented[column]]
            factors = augmented[:, column].copy()
            factors[column] = 0
            # Eliminate all rows in one broadcasted table lookup and XOR.
            augmented ^= table[factors[:, None], augmented[column][None, :]]
        output = reliable, list(erased), augmented[:, n_ecc:].T.copy()
        if state is not None:
            if len(state.erasure_cache) >= 256:
                state.erasure_cache.popitem(last=False)
            state.erasure_cache[key] = output
        return output

    engine._rs_syndromes = syndromes
    engine._build_mds_erasure_table = erasure_table
