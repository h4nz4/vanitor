mod cli;
mod field;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "aarch64", path = "field4_neon.rs")]
mod field4;
mod filter;
mod gpu;
mod output;
mod pass;
mod point;
mod search;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod search4;
mod yaml;

use cli::{Cmd, Opts, USAGE};
use curve25519_dalek::{EdwardsPoint, Scalar};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use field4::Simd;
use filter::{Filters, Matcher, Regexes};
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
use no_simd::{Simd, Group4, Tables4};
use output::{address, save, Saved};
use pass::{Seeds, SEED_SPAN};
use point::Affine;
use search::{clamped, offset, scalar_plus, Group, Tables, CANDS, PAIRS};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use search4::{Group4, Tables4};
use sha2::{Digest, Sha512};

/// Stand-ins on chips with neither AVX2 nor NEON: `Simd::detect()` is always None,
/// and the other types can't be created, so the scalar engine is used and nothing else changes.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod no_simd {
    use crate::point::Affine;
    use crate::search::Tables;

    #[derive(Clone, Copy)]
    pub enum Simd {}

    impl Simd {
        pub const NAME: &str = "";

        pub fn detect() -> Option<Simd> {
            None
        }
    }

    pub struct Tables4 {
        never: Simd,
    }

    impl Tables4 {
        pub fn new(_: &Tables, simd: Simd) -> Tables4 {
            Tables4 { never: simd }
        }
    }

    pub struct Group4 {
        pub keys: Vec<u128>,
        never: Simd,
    }

    impl Group4 {
        pub fn new(simd: Simd) -> Group4 {
            match simd {}
        }

        pub fn compute(&mut self, _: &Tables, t4: &Tables4, _: &Affine) -> Affine {
            let _ = t4.never;
            match self.never {}
        }
    }
}
use std::io::Write;
use std::process::exit;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// set by Ctrl+C, -n, or a failed write; workers check it between groups
static STOP: AtomicBool = AtomicBool::new(false);

const CHECKPOINT_EVERY: Duration = Duration::from_secs(300);

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    exit(1)
}

/// AVX2 or NEON where the CPU has it, otherwise plain 64-bit code
enum Engine<'a> {
    Scalar(Group),
    Simd(Group4, &'a Tables4),
}

impl Engine<'_> {
    fn compute(&mut self, tb: &Tables, c: &Affine) -> Affine {
        match self {
            Engine::Scalar(g) => g.compute(tb, c),
            Engine::Simd(g, t4) => g.compute(tb, t4, c),
        }
    }

    fn keys(&self) -> &[u128] {
        match self {
            Engine::Scalar(g) => &g.keys,
            Engine::Simd(g, _) => &g.keys,
        }
    }

    /// necessary condition for candidate `b`, checked for every candidate
    fn first_match(&self, b: usize, m: &Matcher) -> bool {
        match (m, self) {
            (Matcher::Prefix(f), _) => f.matches_key(self.keys()[b]),
            (Matcher::Regex(r), Engine::Scalar(Group { ys: Some(ys), .. })) => r.first(&ys[b]),
            (Matcher::Regex(_), _) => unreachable!("regex filters need the full-bytes engine"),
        }
    }

    /// whether candidate `b` really is `pk`, as a check of our curve code
    fn agrees(&self, b: usize, pk: &[u8; 32]) -> bool {
        let key_ok = self.keys()[b] == u128::from_be_bytes(pk[..16].try_into().unwrap());
        match self {
            Engine::Scalar(Group { ys: Some(ys), .. }) => key_ok && ys[b][..31] == pk[..31] && ys[b][31] == pk[31] & 0x7F,
            _ => key_ok,
        }
    }
}

struct Ctx<'a> {
    o: &'a Opts,
    tb: &'a Tables,
    t4: Option<&'a Tables4>,
    matcher: &'a Matcher,
    seeds: Option<&'a Seeds>,
    out: &'a Mutex<Box<dyn Write + Send>>,
    calc: AtomicU64,
    seed_count: AtomicU64,
    found: AtomicUsize,
    failed: AtomicBool,
}

impl Ctx<'_> {
    fn write_out(&self, text: &str) -> bool {
        let mut out = self.out.lock().unwrap();
        if let Err(e) = out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
            eprintln!("ERROR: could not write output: {e}; stopping");
            self.failed.store(true, Relaxed);
            STOP.store(true, Relaxed);
            return false;
        }
        true
    }
}

/// ed25519 key expansion of a seed: clamped secret scalar and the second half of the key
fn expand_seed(seed: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    let h = Sha512::digest(seed);
    let mut sk: [u8; 32] = h[..32].try_into().unwrap();
    sk[0] &= 248;
    sk[31] &= 127;
    sk[31] |= 64;
    (sk, h[32..64].try_into().unwrap())
}

/// a fresh random seed, expanded
fn random_key() -> ([u8; 32], [u8; 32]) {
    let mut r = [0u8; 32];
    getrandom::fill(&mut r).unwrap_or_else(|e| fail(&format!("system random generator failed: {e}")));
    expand_seed(&r)
}

fn worker(ctx: &Ctx, thread: usize) {
    let mut g = match (ctx.matcher.needs_full_bytes(), ctx.t4, Simd::detect()) {
        (false, Some(t4), Some(simd)) => Engine::Simd(Group4::new(simd), t4),
        (true, _, _) => Engine::Scalar(Group::new_full()),
        _ => Engine::Scalar(Group::new()),
    };
    let mut cands: Vec<(u64, usize)> = Vec::new();

    'seed: while !STOP.load(Relaxed) {
        ctx.seed_count.fetch_add(1, Relaxed);
        let seed = match ctx.seeds {
            Some(s) => s.take(thread),
            None => {
                let mut r = [0u8; 32];
                getrandom::fill(&mut r).unwrap_or_else(|e| fail(&format!("system random generator failed: {e}")));
                r
            }
        };
        let (sk, mut right) = expand_seed(&seed);
        let mut near = false;

        // first center is sk + 8*PAIRS, so every candidate offset is positive
        let mut base = 8 * PAIRS as u64;
        let mut center = ctx.tb.start(&scalar_plus(&sk, base));
        loop {
            if STOP.load(Relaxed) {
                return;
            }
            // a passphrase seed covers offsets below SEED_SPAN, exactly as in mkp224o
            if ctx.seeds.is_some() && base - 8 * PAIRS as u64 >= SEED_SPAN {
                continue 'seed;
            }
            let next = g.compute(ctx.tb, &center);
            ctx.calc.fetch_add(CANDS as u64, Relaxed);

            cands.clear();
            cands.extend((0..CANDS).filter(|&b| g.first_match(b, ctx.matcher)).map(|b| (offset(base, b), b)));
            // lowest offset first, the order mkp224o finds them in
            cands.sort_unstable();
            for &(off, b) in &cands {
                if ctx.seeds.is_some() && off >= SEED_SPAN {
                    continue;
                }
                let s = scalar_plus(&sk, off);
                if !clamped(&s) {
                    continue 'seed;
                }
                // the saved key always comes from dalek; this also checks our curve code
                let pk = EdwardsPoint::mul_base(&Scalar::from_bytes_mod_order(s)).compress().to_bytes();
                if !g.agrees(b, &pk) {
                    eprintln!("BUG: search produced a key that doesn't match its public key");
                    std::process::abort();
                }
                if !ctx.matcher.full_match(&pk, ctx.o.words) {
                    continue;
                }
                if ctx.seeds.is_some() {
                    right = pass::reseed_right(&right);
                }
                found(ctx, &s, &right, &pk, near && ctx.o.warnnear);
                if ctx.seeds.is_none() || ctx.o.skipnear {
                    // new seed, so that keys found are unrelated
                    continue 'seed;
                }
                near = true;
            }
            base += 8 * CANDS as u64;
            center = next;
        }
    }
}

fn found(ctx: &Ctx, s: &[u8; 32], right: &[u8; 32], pk: &[u8; 32], warn: bool) {
    let o = ctx.o;
    let n = ctx.found.fetch_add(1, Relaxed);
    if o.num > 0 {
        if n >= o.num {
            return;
        }
        if n + 1 == o.num {
            STOP.store(true, Relaxed);
        }
    }
    let addr = address(pk);
    let mut expanded = [0u8; 64];
    expanded[..32].copy_from_slice(s);
    expanded[32..].copy_from_slice(right);

    if o.yaml_out {
        ctx.write_out(&yaml::format(&addr, pk, &expanded, o.raw_yaml, &yaml::utc_now()));
        return;
    }
    match save(&o.dir, &addr, &expanded, pk) {
        Ok(Saved::Ok) => {}
        Ok(Saved::Exists) => {
            eprintln!("directory for {addr} already exists, skipped");
            return;
        }
        Err(e) => {
            eprintln!("ERROR: could not save key {addr}: {e}; stopping");
            ctx.failed.store(true, Relaxed);
            STOP.store(true, Relaxed);
            return;
        }
    }
    if o.print {
        ctx.write_out(&format!("{}{}\n", name(o, &addr), if warn { " warn:near" } else { "" }));
    }
}

fn name(o: &Opts, addr: &str) -> String {
    if o.dir_in_names { o.dir.join(addr).display().to_string() } else { addr.to_string() }
}

fn open_output(o: &Opts) -> Box<dyn Write + Send> {
    match &o.outfile {
        None => Box::new(std::io::stdout()),
        Some((path, overwrite)) => {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .append(!overwrite)
                .truncate(*overwrite)
                .open(path)
                .unwrap_or_else(|e| fail(&format!("failed to open output file \"{}\": {e}", path.display())));
            Box::new(f)
        }
    }
}

fn import_yaml(o: &Opts, out: &Mutex<Box<dyn Write + Send>>) -> ! {
    let (file, host) = o.yaml_in.as_ref().unwrap();
    if let Err(e) = std::fs::create_dir_all(&o.dir) {
        fail(&format!("could not create output directory \"{}\": {e}", o.dir.display()));
    }
    let print = |h: &str| -> Result<(), String> {
        if !o.print {
            return Ok(());
        }
        let mut out = out.lock().unwrap();
        writeln!(out, "{}", name(o, h)).and_then(|()| out.flush()).map_err(|e| format!("could not write output: {e}"))
    };
    let result = match file {
        Some(path) => match std::fs::File::open(path) {
            Ok(f) => yaml::import(std::io::BufReader::new(f), &o.dir, host.as_deref(), o.raw_yaml, print),
            Err(e) => Err(format!("failed to open input file \"{}\": {e}", path.display())),
        },
        None => yaml::import(std::io::stdin().lock(), &o.dir, host.as_deref(), o.raw_yaml, print),
    };
    match result {
        Ok(()) => exit(0),
        Err(e) => fail(&format!("ERROR: {e}")),
    }
}

/// a duration for people: "0.4s", "2.5min", "4.6h", "1.8 days", "3.2 years"
fn human_secs(s: f64) -> String {
    match s {
        s if s < 60.0 => format!("{s:.1}s"),
        s if s < 3600.0 => format!("{:.1}min", s / 60.0),
        s if s < 86400.0 => format!("{:.1}h", s / 3600.0),
        s if s < 365.25 * 86400.0 => format!("{:.1} days", s / 86400.0),
        s => format!("{:.1} years", s / (365.25 * 86400.0)),
    }
}

fn print_filters(o: &Opts, names: &[String]) {
    eprintln!("filters:");
    for (i, n) in names.iter().enumerate() {
        if !o.verbose && i >= 20 {
            let rest = names.len() - i;
            eprintln!("[another {rest} {} not shown]", if rest == 1 { "filter" } else { "filters" });
            break;
        }
        eprintln!("\t{n}");
    }
    eprintln!("in total, {} {}", names.len(), if names.len() == 1 { "filter" } else { "filters" });
}

fn main() {
    let mut o = match cli::parse(std::env::args().skip(1).collect()) {
        Ok(Cmd::Run(o)) => o,
        Ok(Cmd::Help) => {
            println!("{USAGE}");
            exit(0)
        }
        Ok(Cmd::Version) => {
            println!("vanitor {}", env!("CARGO_PKG_VERSION"));
            exit(0)
        }
        Err(e) => fail(&e),
    };
    if o.threads == 0 {
        o.threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    }
    let out = Mutex::new(open_output(&o));
    if o.yaml_in.is_some() {
        import_yaml(&o, &out);
    }

    let matcher = if o.regex {
        Matcher::Regex(Regexes::new(&o.filters).unwrap_or_else(|e| fail(&e)))
    } else {
        Matcher::Prefix(Filters::new(&o.filters).unwrap_or_else(|e| fail(&e)))
    };
    if !o.yaml_out {
        if let Err(e) = std::fs::create_dir_all(&o.dir) {
            fail(&format!("could not create output directory \"{}\": {e}", o.dir.display()));
        }
    }

    let seeds = o.passphrase.as_ref().map(|p| {
        if !o.quiet {
            eprint!("expanding passphrase (may take a while)...");
        }
        let orig = pass::expand(p).unwrap_or_else(|e| fail(&e));
        if !o.quiet {
            eprintln!(" done.");
            if o.num != 1 && !o.skipnear && !o.warnnear {
                eprintln!(
                    "CAUTION: avoid using keys generated with the same password for unrelated\n\
                     \x20        services, as single leaked key may help an attacker to regenerate\n\
                     \x20        related keys; to silence this warning, pass --skipnear or --warnnear."
                );
            }
        }
        let done = match &o.checkpoint {
            Some(cp) => pass::read_checkpoint(cp).unwrap_or_else(|e| fail(&e)).unwrap_or(0),
            None => 0,
        };
        Seeds::new(orig, done, o.threads)
    });

    let tb = Tables::new();
    // turns NEON off too; the name is from before there was a NEON engine
    let simd = if std::env::var_os("MKP224O_NO_AVX2").is_some() || matcher.needs_full_bytes() {
        None
    } else {
        Simd::detect()
    };
    let t4 = simd.filter(|_| !o.gpu).map(|a| Tables4::new(&tb, a));
    let mut gpu = o.gpu.then(|| gpu::open().unwrap_or_else(|e| fail(&format!("--gpu: {e}"))));
    let tries = matcher.tries_per_key(o.words);
    if !o.quiet {
        print_filters(&o, &matcher.names());
        if let Some(t) = tries {
            eprintln!("on average one key per {t:.1e} tries");
        }
        match &gpu {
            Some(g) => eprintln!("using GPU {} ({} work-items)", g.name, g.items),
            None => eprintln!(
                "using {} {} ({})",
                o.threads,
                if o.threads == 1 { "thread" } else { "threads" },
                if t4.is_some() { Simd::NAME } else { "scalar" }
            ),
        }
    }

    // first Ctrl+C stops cleanly after keys being written; a second one exits at once
    let _ = ctrlc::set_handler(|| {
        if STOP.swap(true, Relaxed) {
            exit(130);
        }
    });

    let ctx = Ctx {
        o: &o,
        tb: &tb,
        t4: t4.as_ref(),
        matcher: &matcher,
        seeds: seeds.as_ref(),
        out: &out,
        calc: AtomicU64::new(0),
        seed_count: AtomicU64::new(0),
        found: AtomicUsize::new(0),
        failed: AtomicBool::new(false),
    };
    let save_checkpoint = || {
        if let (Some(cp), Some(s)) = (&o.checkpoint, &seeds) {
            if let Err(e) = pass::write_checkpoint(cp, s.finished()) {
                eprintln!("ERROR: could not save checkpoint to \"{}\": {e}", cp.display());
            }
        }
    };

    std::thread::scope(|scope| {
        // the GPU handles may not be shared between threads, so its thread owns them
        match (gpu.take(), &matcher) {
            (Some(g), Matcher::Prefix(f)) => {
                let ctx = &ctx;
                scope.spawn(move || {
                    if let Err(e) = gpu::run(ctx, &g, f) {
                        eprintln!("ERROR: {e}; stopping");
                        ctx.failed.store(true, Relaxed);
                        STOP.store(true, Relaxed);
                    }
                });
            }
            (Some(_), _) => unreachable!("the command line rejects --gpu with --regex"),
            (None, _) => {
                for t in 0..o.threads {
                    let ctx = &ctx;
                    scope.spawn(move || worker(ctx, t));
                }
            }
        }
        let start = Instant::now();
        let (mut last, mut last_cp) = (start, start);
        let (mut last_calc, mut last_found, mut last_seeds) = (0, 0, 0);
        while !STOP.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(100));
            let now = Instant::now();
            if now - last_cp >= CHECKPOINT_EVERY {
                save_checkpoint();
                last_cp = now;
            }
            let Some(every) = o.stats else { continue };
            if now - last < every {
                continue;
            }
            let (calc, found, seeds) = (ctx.calc.load(Relaxed), ctx.found.load(Relaxed) as u64, ctx.seed_count.load(Relaxed));
            // -T: rates since the start instead of since the last report
            let (from, c0, f0, s0) = if o.stats_total { (start, 0, 0, 0) } else { (last, last_calc, last_found, last_seeds) };
            let secs = (now - from).as_secs_f64();
            let rate = (calc - c0) as f64 / secs;
            // mkp224o's fields first, so scripts that read them keep working
            let perkey = match tries {
                Some(t) if rate > 0.0 => format!(", perkey:~{}", human_secs(t / rate)),
                _ => String::new(),
            };
            eprintln!(
                ">calc/sec:{:.6}, succ/sec:{:.6}, rest/sec:{:.6}, elapsed:{:.6}sec{perkey}",
                rate,
                (found - f0) as f64 / secs,
                (seeds - s0) as f64 / secs,
                (now - start).as_secs_f64()
            );
            (last, last_calc, last_found, last_seeds) = (now, calc, found, seeds);
        }
    });
    // workers are done; seeds they didn't finish stay unfinished in the checkpoint
    save_checkpoint();
    if ctx.failed.load(Relaxed) {
        exit(1);
    }
}
