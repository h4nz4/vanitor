//! --gpu: the paired search on a GPU through OpenCL. OpenCL comes with the GPU driver and is
//! loaded at run time, so the program still starts on machines without it.
//!
//! Every work-item searches from its own random seed, like a CPU thread, and gets a new seed
//! after it finds a key, so keys are unrelated. The GPU only applies the first 64 bits of the
//! filters; the host recomputes each hit with curve25519-dalek and runs the full filter check.

use crate::field::Fe;
use crate::filter::Filters;
use crate::point::{Affine, Curve};
use crate::search::{clamped, scalar_plus};
use crate::{found, random_key, Ctx, STOP};
use curve25519_dalek::{EdwardsPoint, Scalar};
use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::{CL_DEVICE_TYPE_GPU, Device};
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::platform::get_platforms;
use opencl3::program::Program;
use opencl3::types::CL_BLOCKING;
use std::sync::atomic::Ordering::Relaxed;

const SOURCE: [&str; 2] = [include_str!("gpu_field.cl"), include_str!("gpu.cl")];
/// pairs per work-item and launch
const K: usize = 256;
const CANDS: usize = 2 * K + 1;
const LOCAL: usize = 64;
/// work-items per compute unit; measured on an RTX 5070, larger counts gained under 4%
const PER_UNIT: usize = 5120;

pub struct Gpu {
    context: Context,
    queue: CommandQueue,
    kernel: Kernel,
    pub name: String,
    /// work-items that fit the device
    pub items: usize,
}

fn err(what: &str) -> impl Fn(opencl3::error_codes::ClError) -> String + '_ {
    move |e| format!("{what}: OpenCL error {e}")
}

fn buf<T>(gpu: &Gpu, flags: u64, len: usize) -> Result<Buffer<T>, String> {
    unsafe { Buffer::<T>::create(&gpu.context, flags, len.max(1), std::ptr::null_mut()) }.map_err(err("GPU memory"))
}

/// first GPU of the first OpenCL platform that has one
pub fn open() -> Result<Gpu, String> {
    let platforms = get_platforms().map_err(|e| format!("no OpenCL available (is a GPU driver installed?): {e}"))?;
    let id = platforms
        .iter()
        .find_map(|p| p.get_devices(CL_DEVICE_TYPE_GPU).ok().and_then(|d| d.first().copied()))
        .ok_or("no GPU found through OpenCL")?;
    let device = Device::new(id);
    let units = device.max_compute_units().map_err(err("device query"))? as usize;
    let max_alloc = device.max_mem_alloc_size().map_err(err("device query"))? as usize;
    let mem = device.global_mem_size().map_err(err("device query"))? as usize;
    // the two scratch buffers are the big ones: K + 1 field elements of 40 bytes per work-item
    // each; together they get at most half the GPU memory
    let fit = (max_alloc / ((K + 1) * 40)).min(mem / 4 / ((K + 1) * 40));
    let items = (units * PER_UNIT).min(fit) / LOCAL * LOCAL;
    if items == 0 {
        return Err("GPU has too little memory".into());
    }
    let context = Context::from_device(&device).map_err(err("context"))?;
    // the OpenCL 1.x call: Apple's OpenCL stops at 1.2 and lacks the newer one
    #[allow(deprecated)]
    let queue = CommandQueue::create_default(&context, 0).map_err(err("queue"))?;
    // one string: building from two separate source strings crashed (NVIDIA driver 610.88)
    let program = Program::create_and_build_from_source(&context, &SOURCE.concat(), "-cl-std=CL1.2")
        .map_err(|log| format!("GPU kernel failed to build:\n{log}"))?;
    let kernel = Kernel::create(&program, "search").map_err(err("kernel"))?;
    Ok(Gpu { name: device.name().unwrap_or_default(), context, queue, kernel, items })
}

/// donna's curve25519_expand: 26/25-bit limbs
pub fn limbs(fe: &Fe) -> [u32; 10] {
    let b = fe.to_bytes();
    let w = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as u64;
    let (x0, x1, x2, x3, x4, x5, x6, x7) = (w(0), w(4), w(8), w(12), w(16), w(20), w(24), w(28));
    [
        x0 & 0x3ffffff,
        ((x1 << 32 | x0) >> 26) & 0x1ffffff,
        ((x2 << 32 | x1) >> 19) & 0x3ffffff,
        ((x3 << 32 | x2) >> 13) & 0x1ffffff,
        (x3 >> 6) & 0x3ffffff,
        x4 & 0x1ffffff,
        ((x5 << 32 | x4) >> 25) & 0x3ffffff,
        ((x6 << 32 | x5) >> 19) & 0x1ffffff,
        ((x7 << 32 | x6) >> 12) & 0x3ffffff,
        (x7 >> 6) & 0x1ffffff,
    ]
    .map(|v| v as u32)
}

/// x, y, xy of i*Q for i = 1..=K, then of the step CANDS*Q, then d; the kernel's `tab`
fn table() -> Vec<u32> {
    let curve = Curve::new();
    let q = curve.mul_base(&scalar_plus(&[0; 32], 8));
    let mut out = Vec::with_capacity((K + 1) * 30 + 10);
    let mut push = |a: Affine| {
        for f in [a.x, a.y, a.xy] {
            out.extend(limbs(&f));
        }
    };
    let mut p = q;
    for _ in 0..K {
        push(p.affine());
        p = curve.add(&p, &q);
    }
    push(curve.mul_base(&scalar_plus(&[0; 32], 8 * CANDS as u64)).affine());
    out.extend(limbs(&curve.d));
    out
}

/// the kernel's `fbits`: bit n is set if some run can match a key whose first 12 bits are n
fn prefix_bits(runs: &[(u64, Vec<u64>)]) -> Vec<u32> {
    let mut bits = vec![0u32; 128];
    for (mask, vals) in runs {
        // a run shorter than 12 bits leaves the rest of the 12 free
        let span = 1usize << 12u32.saturating_sub(mask.count_ones());
        for v in vals {
            let top = (v >> 52) as usize & !(span - 1);
            for n in top..top + span {
                bits[n / 32] |= 1 << (n % 32);
            }
        }
    }
    bits
}

/// starting center sk + 8*K of each key, on all CPU cores
fn centers(sks: &[[u8; 32]]) -> Vec<Affine> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = sks.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let parts: Vec<_> = sks
            .chunks(chunk)
            .map(|c| {
                s.spawn(move || {
                    let curve = Curve::new();
                    c.iter().map(|sk| curve.mul_base(&scalar_plus(sk, 8 * K as u64)).affine()).collect::<Vec<_>>()
                })
            })
            .collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    })
}

pub struct Search<'a> {
    gpu: &'a Gpu,
    items: usize,
    cx: Buffer<u32>,
    cy: Buffer<u32>,
    scratch: Buffer<u32>,
    tscr: Buffer<u32>,
    tab: Buffer<u32>,
    fbits: Buffer<u32>,
    fmask: Buffer<u64>,
    fstart: Buffer<u32>,
    nruns: u32,
    fvals: Buffer<u64>,
    found: Buffer<u32>,
    /// room for hits in `found`; grows when a launch reports more
    maxfound: usize,
    dump: Buffer<u64>,
    /// per work-item: secret scalar, second key half, launches since its seed
    sk: Vec<[u8; 32]>,
    right: Vec<[u8; 32]>,
    launches: Vec<u64>,
}

impl<'a> Search<'a> {
    /// `dump_len`: room for every candidate key, only for tests
    pub fn new(gpu: &'a Gpu, items: usize, runs: &[(u64, Vec<u64>)], dump_len: usize) -> Result<Search<'a>, String> {
        let (sk, right): (Vec<_>, Vec<_>) = (0..items).map(|_| random_key()).unzip();
        let mut s = Search {
            gpu,
            items,
            cx: buf(gpu, CL_MEM_READ_WRITE, 10 * items)?,
            cy: buf(gpu, CL_MEM_READ_WRITE, 10 * items)?,
            scratch: buf(gpu, CL_MEM_READ_WRITE, (K + 1) * 10 * items)?,
            tscr: buf(gpu, CL_MEM_READ_WRITE, (K + 1) * 10 * items)?,
            tab: buf(gpu, CL_MEM_READ_ONLY, (K + 1) * 30 + 10)?,
            fbits: buf(gpu, CL_MEM_READ_ONLY, 128)?,
            fmask: buf(gpu, CL_MEM_READ_ONLY, runs.len())?,
            fstart: buf(gpu, CL_MEM_READ_ONLY, runs.len() + 1)?,
            nruns: runs.len() as u32,
            fvals: buf(gpu, CL_MEM_READ_ONLY, runs.iter().map(|r| r.1.len()).sum())?,
            // one hit per work-item fits from the start
            found: buf(gpu, CL_MEM_READ_WRITE, 1 + 2 * items)?,
            maxfound: items,
            dump: buf(gpu, CL_MEM_READ_WRITE, dump_len)?,
            sk,
            right,
            launches: vec![0; items],
        };
        // limb i of work-item g at i*items + g, so neighbouring work-items read neighbouring words
        let (mut cx, mut cy) = (vec![0u32; 10 * items], vec![0u32; 10 * items]);
        for (g, c) in centers(&s.sk).iter().enumerate() {
            let (lx, ly) = (limbs(&c.x), limbs(&c.y));
            for i in 0..10 {
                cx[i * items + g] = lx[i];
                cy[i * items + g] = ly[i];
            }
        }
        let mut fstart = vec![0u32];
        let mut fvals = Vec::new();
        for (_, v) in runs {
            fvals.extend_from_slice(v);
            fstart.push(fvals.len() as u32);
        }
        let fmask: Vec<u64> = runs.iter().map(|r| r.0).collect();
        let q = &gpu.queue;
        unsafe {
            let w = err("GPU upload");
            q.enqueue_write_buffer(&mut s.cx, CL_BLOCKING, 0, &cx, &[]).map_err(&w)?;
            q.enqueue_write_buffer(&mut s.cy, CL_BLOCKING, 0, &cy, &[]).map_err(&w)?;
            q.enqueue_write_buffer(&mut s.tab, CL_BLOCKING, 0, &table(), &[]).map_err(&w)?;
            q.enqueue_write_buffer(&mut s.fbits, CL_BLOCKING, 0, &prefix_bits(runs), &[]).map_err(&w)?;
            if !runs.is_empty() {
                q.enqueue_write_buffer(&mut s.fmask, CL_BLOCKING, 0, &fmask, &[]).map_err(&w)?;
                q.enqueue_write_buffer(&mut s.fvals, CL_BLOCKING, 0, &fvals, &[]).map_err(&w)?;
            }
            q.enqueue_write_buffer(&mut s.fstart, CL_BLOCKING, 0, &fstart, &[]).map_err(&w)?;
        }
        Ok(s)
    }

    /// one launch; returns the hits as (work-item, scalar offset from its secret key)
    pub fn launch(&mut self, dumpmode: bool) -> Result<Vec<(usize, u64)>, String> {
        let q = &self.gpu.queue;
        let mut count = [0u32];
        let mut found = Vec::new();
        unsafe {
            q.enqueue_write_buffer(&mut self.found, CL_BLOCKING, 0, &[0u32], &[]).map_err(err("GPU upload"))?;
            ExecuteKernel::new(&self.gpu.kernel)
                .set_arg(&self.cx)
                .set_arg(&self.cy)
                .set_arg(&self.scratch)
                .set_arg(&self.tscr)
                .set_arg(&self.tab)
                .set_arg(&(K as u32))
                .set_arg(&self.fbits)
                .set_arg(&self.fmask)
                .set_arg(&self.fstart)
                .set_arg(&self.nruns)
                .set_arg(&self.fvals)
                .set_arg(&self.found)
                .set_arg(&(self.maxfound as u32))
                .set_arg(&self.dump)
                .set_arg(&(dumpmode as u32))
                .set_global_work_size(self.items)
                .set_local_work_size(LOCAL)
                .enqueue_nd_range(q)
                .map_err(err("GPU launch"))?;
            q.enqueue_read_buffer(&self.found, CL_BLOCKING, 0, &mut count, &[]).map_err(err("GPU download"))?;
            let n = (count[0] as usize).min(self.maxfound);
            if n > 0 {
                found.resize(2 * n, 0);
                q.enqueue_read_buffer(&self.found, CL_BLOCKING, 4, &mut found, &[]).map_err(err("GPU download"))?;
            }
        }
        // more hits than room (very short filters): this launch's extra hits are skipped, which
        // only costs speed, and the next launches get room for all of them
        if count[0] as usize > self.maxfound {
            self.maxfound = (count[0] as usize).next_power_of_two();
            self.found = buf(self.gpu, CL_MEM_READ_WRITE, 1 + 2 * self.maxfound)?;
        }
        let hits = found.chunks(2).map(|h| (h[0] as usize, self.offset(h[0] as usize, h[1] as u64))).collect();
        for l in &mut self.launches {
            *l += 1;
        }
        Ok(hits)
    }

    /// offset from the secret key of candidate `b` of work-item `g` in its current launch
    fn offset(&self, g: usize, b: u64) -> u64 {
        let center = 8 * K as u64 + self.launches[g] * 8 * CANDS as u64;
        let i = b.div_ceil(2);
        if b % 2 == 1 { center + 8 * i } else { center - 8 * i }
    }

    /// new random seed for work-item `g`
    pub fn reseed(&mut self, g: usize) -> Result<(), String> {
        (self.sk[g], self.right[g]) = random_key();
        self.launches[g] = 0;
        let c = Curve::new().mul_base(&scalar_plus(&self.sk[g], 8 * K as u64)).affine();
        let (lx, ly) = (limbs(&c.x), limbs(&c.y));
        let q = &self.gpu.queue;
        for i in 0..10 {
            let at = (i * self.items + g) * 4;
            unsafe {
                q.enqueue_write_buffer(&mut self.cx, CL_BLOCKING, at, &lx[i..i + 1], &[]).map_err(err("GPU upload"))?;
                q.enqueue_write_buffer(&mut self.cy, CL_BLOCKING, at, &ly[i..i + 1], &[]).map_err(err("GPU upload"))?;
            }
        }
        Ok(())
    }
}

fn public_key(s: &[u8; 32]) -> [u8; 32] {
    EdwardsPoint::mul_base(&Scalar::from_bytes_mod_order(*s)).compress().to_bytes()
}

/// runs until STOP; errors stop the whole program
pub fn run(ctx: &Ctx, gpu: &Gpu, filters: &Filters) -> Result<(), String> {
    let runs = filters.gpu_runs();
    let mut s = Search::new(gpu, gpu.items, &runs, 0)?;
    ctx.seed_count.fetch_add(gpu.items as u64, Relaxed);
    let gpu_hit = |pk: &[u8; 32]| {
        let key = u64::from_be_bytes(pk[..8].try_into().unwrap());
        runs.iter().any(|(m, v)| v.binary_search(&(key & m)).is_ok())
    };
    while !STOP.load(Relaxed) {
        let mut hits = s.launch(false)?;
        ctx.calc.fetch_add((gpu.items * CANDS) as u64, Relaxed);
        // per work-item, lowest offset first, as the CPU search finds them
        hits.sort_unstable();
        let mut done = None;
        for (g, off) in hits {
            if done == Some(g) {
                continue;
            }
            let sc = scalar_plus(&s.sk[g], off);
            if !clamped(&sc) {
                done = Some(g);
                s.reseed(g)?;
                ctx.seed_count.fetch_add(1, Relaxed);
                continue;
            }
            let pk = public_key(&sc);
            if !gpu_hit(&pk) {
                eprintln!("BUG: GPU reported a key that doesn't match its filters");
                std::process::abort();
            }
            if ctx.matcher.full_match(&pk, ctx.o.words) {
                found(ctx, &sc, &s.right[g], &pk, false);
                // new seed, so that keys found are unrelated
                done = Some(g);
                s.reseed(g)?;
                ctx.seed_count.fetch_add(1, Relaxed);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// cargo test --release gpu -- --ignored (needs a GPU)
    #[test]
    #[ignore]
    fn every_candidate_matches_dalek() {
        let gpu = open().unwrap();
        let items = 128;
        let mut s = Search::new(&gpu, items, &[], CANDS * items).unwrap();
        // the second launch covers the step to the next center, the reseed covers that path
        for round in 0..3 {
            if round == 2 {
                s.reseed(5).unwrap();
            }
            let offsets: Vec<Vec<u64>> =
                (0..items).map(|g| (0..CANDS as u64).map(|b| s.offset(g, b)).collect()).collect();
            s.launch(true).unwrap();
            let mut keys = vec![0u64; CANDS * items];
            unsafe { gpu.queue.enqueue_read_buffer(&s.dump, CL_BLOCKING, 0, &mut keys, &[]).unwrap() };
            for g in 0..items {
                for b in 0..CANDS {
                    let pk = public_key(&scalar_plus(&s.sk[g], offsets[g][b]));
                    assert_eq!(u64::from_le_bytes(pk[..8].try_into().unwrap()), keys[b * items + g], "round {round}, item {g}, candidate {b}");
                }
            }
        }
    }

    #[test]
    fn prefix_bits_pass_every_match() {
        let f = Filters::new(&["ab", "q", "zzzzzzzzzzzzzzz"].map(String::from)).unwrap();
        let runs = f.gpu_runs();
        let bits = prefix_bits(&runs);
        let mut x = 0x9e3779b97f4a7c15u64;
        for i in 0..200_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // also keys right next to each filter value
            let key = if i % 2 == 0 { x } else { runs[(i / 2) as usize % runs.len()].1[0] | (x >> 60) };
            let top = (key >> 52) as usize;
            let hit = runs.iter().any(|(m, v)| v.binary_search(&(key & m)).is_ok());
            assert!(!hit || bits[top / 32] >> (top % 32) & 1 == 1, "{key:016x}");
        }
        // "q" covers 1/32 of all prefixes, "ab" 1/1024, the long one a single 12-bit prefix
        let set: u32 = bits.iter().map(|b| b.count_ones()).sum();
        assert_eq!(set, 128 + 4 + 1);
    }

    /// cargo test --release gpu_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn gpu_speed() {
        let gpu = open().unwrap();
        let f = Filters::new(&["zzzzzzzzzzzz".to_string()]).unwrap();
        let mut s = Search::new(&gpu, gpu.items, &f.gpu_runs(), 0).unwrap();
        s.launch(false).unwrap();
        let (n, t) = (100, std::time::Instant::now());
        for _ in 0..n {
            s.launch(false).unwrap();
        }
        let secs = t.elapsed().as_secs_f64();
        eprintln!("{:.0}M keys/s, {:.1} ms per launch", (n * gpu.items * CANDS) as f64 / secs / 1e6, secs * 1e3 / n as f64);
    }

    #[test]
    #[ignore]
    fn hit_buffer_grows() {
        // a 1-character filter: about 16 hits per work-item, far more than the starting room
        let gpu = open().unwrap();
        let f = Filters::new(&["a".to_string()]).unwrap();
        let items = 1024;
        let mut s = Search::new(&gpu, items, &f.gpu_runs(), 0).unwrap();
        assert_eq!(s.launch(false).unwrap().len(), items, "first launch fills its room");
        let hits = s.launch(false).unwrap();
        let expected = (items * CANDS) as f64 / 32.0;
        assert!((hits.len() as f64) > expected * 0.9 && (hits.len() as f64) < expected * 1.1, "{} hits", hits.len());
        for (g, off) in hits {
            let pk = public_key(&scalar_plus(&s.sk[g], off));
            assert!(crate::output::base32(&pk).starts_with('a'));
        }
    }

    #[test]
    #[ignore]
    fn hits_are_reported() {
        // a 2-character filter: about one hit per 1024 candidates
        let gpu = open().unwrap();
        let f = Filters::new(&["ab".to_string()]).unwrap();
        let items = 1024;
        let mut s = Search::new(&gpu, items, &f.gpu_runs(), 0).unwrap();
        let sk = s.sk.clone();
        let hits = s.launch(false).unwrap();
        let expected = (items * CANDS) as f64 / 1024.0;
        assert!((hits.len() as f64) > expected * 0.8 && (hits.len() as f64) < expected * 1.2, "{} hits", hits.len());
        for (g, off) in hits {
            let pk = public_key(&scalar_plus(&sk[g], off));
            assert!(crate::output::base32(&pk).starts_with("ab"));
        }
    }
}
