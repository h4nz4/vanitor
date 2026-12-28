// Paired search on the GPU, one center per work-item. Same math as search.rs: candidates
// P + i*Q and P - i*Q (Q = 8*B, i = 1..K) share one inversion of (1 - t)(1 + t), batched over
// the work-item's K pairs plus the step to its next center.
// Field arithmetic is gpu_field.cl (ed25519-donna's 32-bit code), prepended by the host.
//
// tab (constant): for j = 0..K, (j*3 + 0/1/2)*10 holds x, y, x*y of (j+1)*Q, except j = K,
// which holds the step S = (2K+1)*Q; d follows at (K+1)*30.

typedef uint fe[10];

// element j of this work-item in a buffer laid out limb-major, so neighbours read neighbours
inline void ld(fe o, __global const uint *buf, uint j) {
	size_t g = get_global_id(0), n = get_global_size(0);
	for (int i = 0; i < 10; i++) o[i] = buf[(j * 10 + i) * n + g];
}

inline void st(__global uint *buf, uint j, const fe v) {
	size_t g = get_global_id(0), n = get_global_size(0);
	for (int i = 0; i < 10; i++) buf[(j * 10 + i) * n + g] = v[i];
}

inline void ldc(fe o, __constant const uint *tab, uint at) {
	for (int i = 0; i < 10; i++) o[i] = tab[at * 10 + i];
}

// low 64 bits of y = the first 8 public key bytes, little-endian. Limbs can be one over their
// width after a multiply, so they are added, not ORed. Equals the canonical value unless
// y >= p (chance 2^-250); the host recomputes every match anyway.
inline ulong low64(const fe y) {
	return (ulong)y[0] + ((ulong)y[1] << 26) + ((ulong)y[2] << 51);
}

// Filters: the first 64 bits of every prefix filter, as big-endian numbers, one sorted run per
// prefix length: run r covers fvals[fstart[r] .. fstart[r + 1]) and is compared under fmask[r].
// A hit is only a necessary condition; the host checks the whole key.
#define FILTER_ARGS __global const ulong *restrict fmask, __global const uint *restrict fstart, uint nruns, \
	__global const ulong *restrict fvals
// fbits: bit n set if some filter can match a key whose first 12 bits are n; copied to local
// memory, it rejects almost every candidate before the binary searches
#define FBITS 128

inline bool filtered(ulong key, FILTER_ARGS) {
	for (uint r = 0; r < nruns; r++) {
		ulong v = key & fmask[r];
		uint lo = fstart[r], hi = fstart[r + 1], end = hi;
		while (lo < hi) {
			uint mid = (lo + hi) / 2;
			if (fvals[mid] < v) lo = mid + 1; else hi = mid;
		}
		if (lo < end && fvals[lo] == v) return true;
	}
	return false;
}

inline void check(const fe y, uint b, __local const uint *bits, FILTER_ARGS, __global uint *found,
                  uint maxfound, __global ulong *dump, uint dumpmode) {
	ulong key = low64(y);
	ulong be = as_ulong(as_uchar8(key).s76543210);
	uint top = (uint)(be >> 52);
	if (dumpmode) {
		dump[(size_t)b * get_global_size(0) + get_global_id(0)] = key;
	} else if ((bits[top >> 5] >> (top & 31) & 1) && filtered(be, fmask, fstart, nruns, fvals)) {
		uint idx = atomic_inc(found);
		if (idx < maxfound) {
			found[1 + 2 * idx] = (uint)get_global_id(0);
			found[2 + 2 * idx] = b;
		}
	}
}

__kernel void search(__global uint *cx_buf, __global uint *cy_buf, __global uint *scratch, __global uint *tscr,
                     __constant uint *tab, uint K, __global const uint *fbits, FILTER_ARGS,
                     __global uint *found, uint maxfound, __global ulong *dump, uint dumpmode) {
	__local uint bits[FBITS];
	for (uint i = get_local_id(0); i < FBITS; i += get_local_size(0)) bits[i] = fbits[i];
	barrier(CLK_LOCAL_MEM_FENCE);
	fe one = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
	fe cx, cy, cxy, d, k, x2, y2, xy2, t, t2, den, acc, inv, pre, ij, a, b, s, u, w, yp, ym;
	fe nx, ny;

	ld(cx, cx_buf, 0);
	ld(cy, cy_buf, 0);
	curve25519_mul(cxy, cx, cy);
	ldc(d, tab, (K + 1) * 3);
	curve25519_mul(k, cxy, d);

	// forward pass of the batched inversion; scratch keeps the running products
	curve25519_copy(acc, one);
	for (uint j = 0; j <= K; j++) {
		ldc(xy2, tab, j * 3 + 2);
		curve25519_mul(t, k, xy2);
		curve25519_square(t2, t);
		curve25519_sub_reduce(den, one, t2);
		st(scratch, j, acc);
		st(tscr, j, t);
		curve25519_mul(acc, acc, den);
	}
	curve25519_recip(inv, acc);

	// backward pass: t is stored (saves a multiply, 10% faster on an RTX 5070), den is
	// recomputed (storing it too made the kernel memory-bound, 8% slower)
	for (int j = (int)K; j >= 0; j--) {
		ld(t, tscr, j);
		curve25519_square(t2, t);
		curve25519_sub_reduce(den, one, t2);
		ld(pre, scratch, j);
		curve25519_mul(ij, inv, pre); // 1 / ((1 - t)(1 + t)) for this j
		curve25519_mul(inv, inv, den);

		ldc(x2, tab, j * 3);
		ldc(y2, tab, j * 3 + 1);
		curve25519_mul(a, cy, y2);
		curve25519_mul(b, cx, x2);
		// y(P + Q) = (y1y2 + x1x2) / (1 - t)
		curve25519_add_reduce(s, a, b);
		curve25519_add_reduce(w, one, t);
		curve25519_mul(u, s, w);
		curve25519_mul(yp, u, ij);
		if (j == (int)K) {
			// next center P + S; x(P + S) = (x1y2 + y1x2) / (1 + t)
			curve25519_mul(a, cx, y2);
			curve25519_mul(b, cy, x2);
			curve25519_add_reduce(s, a, b);
			curve25519_sub_reduce(w, one, t);
			curve25519_mul(u, s, w);
			curve25519_mul(nx, u, ij);
			curve25519_copy(ny, yp);
			continue;
		}
		// y(P - Q) = (y1y2 - x1x2) / (1 + t)
		curve25519_sub_reduce(s, a, b);
		curve25519_sub_reduce(w, one, t);
		curve25519_mul(u, s, w);
		curve25519_mul(ym, u, ij);
		check(yp, 2 * j + 1, bits, fmask, fstart, nruns, fvals, found, maxfound, dump, dumpmode);
		check(ym, 2 * j + 2, bits, fmask, fstart, nruns, fvals, found, maxfound, dump, dumpmode);
	}
	check(cy, 0, bits, fmask, fstart, nruns, fvals, found, maxfound, dump, dumpmode);

	st(cx_buf, 0, nx);
	st(cy_buf, 0, ny);
}
