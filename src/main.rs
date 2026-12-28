mod field;
mod field4;
mod filter;
mod output;
mod point;
mod search;
mod search4;

use curve25519_dalek::{EdwardsPoint, Scalar};
use field4::Avx2;
use filter::Filters;
use output::{address, save, Saved};
use point::Affine;
use search::{clamped, offset, scalar_plus, Group, Tables, CANDS, PAIRS};
use search4::{Group4, Tables4};
use sha2::{Digest, Sha512};
use std::path::PathBuf;
use std::process::exit;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

const USAGE: &str = "\
Usage: mkp224o-rs FILTER [FILTER...] [OPTION...]
       mkp224o-rs -f FILTERFILE [OPTION...]
Generates Tor v3 onion keys whose address starts with one of the filters.
Options:
  -f FILE     read filters from FILE, one per line (# and // start comments)
  -d DIR      output directory (default: current directory)
  -n NUM      stop after NUM keys (default: 0, run until stopped)
  -t NUM      number of threads (default: all CPUs)
  -s          print statistics every 10 seconds
  -S SECONDS  print statistics every SECONDS seconds
  -q          don't print diagnostic output
  -x          don't print found addresses
  -h          print this help";

struct Opts {
    filters: Vec<String>,
    dir: PathBuf,
    num: usize,
    threads: usize,
    stats: Option<Duration>,
    quiet: bool,
    print: bool,
}

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    exit(1)
}

fn parse_args() -> Opts {
    let mut o = Opts {
        filters: Vec::new(),
        dir: PathBuf::from("."),
        num: 0,
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        stats: None,
        quiet: false,
        print: true,
    };
    let mut args = std::env::args().skip(1);
    let value = |flag: &str, args: &mut dyn Iterator<Item = String>| -> String {
        args.next().unwrap_or_else(|| fail(&format!("{flag} needs a value")))
    };
    let number = |flag: &str, s: String| -> u64 { s.parse().unwrap_or_else(|_| fail(&format!("{flag}: \"{s}\" is not a number"))) };
    while let Some(a) = args.next() {
        match a.as_str() {
            "-d" => o.dir = PathBuf::from(value("-d", &mut args)),
            "-n" => o.num = number("-n", value("-n", &mut args)) as usize,
            "-t" | "-j" => o.threads = number("-t", value("-t", &mut args)) as usize,
            "-s" => o.stats = Some(Duration::from_secs(10)),
            "-S" => o.stats = Some(Duration::from_secs(number("-S", value("-S", &mut args)).max(1))),
            "-q" => o.quiet = true,
            "-x" => o.print = false,
            "-f" => {
                let path = value("-f", &mut args);
                let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(&format!("could not read filter file \"{path}\": {e}")));
                // trim also handles Windows line endings
                o.filters.extend(text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//")).map(String::from));
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                exit(0)
            }
            s if s.starts_with('-') => fail(&format!("unknown option {s}\n\n{USAGE}")),
            _ => o.filters.push(a),
        }
    }
    if o.filters.is_empty() {
        fail(USAGE)
    }
    if o.threads == 0 {
        fail("-t must be at least 1")
    }
    o
}

/// AVX2 where the CPU has it, otherwise plain 64-bit code
enum Engine<'a> {
    Scalar(Group),
    Avx2(Group4, &'a Tables4),
}

impl Engine<'_> {
    fn compute(&mut self, tb: &Tables, c: &Affine) -> Affine {
        match self {
            Engine::Scalar(g) => g.compute(tb, c),
            Engine::Avx2(g, t4) => g.compute(tb, t4, c),
        }
    }

    fn keys(&self) -> &[u128] {
        match self {
            Engine::Scalar(g) => &g.keys,
            Engine::Avx2(g, _) => &g.keys,
        }
    }
}

#[derive(Default)]
struct Shared {
    stop: AtomicBool,
    failed: AtomicBool,
    calc: AtomicU64,
    seeds: AtomicU64,
    found: AtomicUsize,
}

fn worker(tb: &Tables, t4: Option<&Tables4>, filters: &Filters, o: &Opts, sh: &Shared) {
    let mut g = match (t4, Avx2::detect()) {
        (Some(t4), Some(avx2)) => Engine::Avx2(Group4::new(avx2), t4),
        _ => Engine::Scalar(Group::new()),
    };
    'seed: while !sh.stop.load(Relaxed) {
        sh.seeds.fetch_add(1, Relaxed);
        let mut seed = [0u8; 32];
        getrandom::fill(&mut seed).unwrap_or_else(|e| fail(&format!("system random generator failed: {e}")));
        let h = Sha512::digest(seed);
        let mut sk: [u8; 32] = h[..32].try_into().unwrap();
        sk[0] &= 248;
        sk[31] &= 127;
        sk[31] |= 64;

        // first center is sk + 8*PAIRS, so every candidate offset is positive
        let mut base = 8 * PAIRS as u64;
        let mut center = tb.start(&scalar_plus(&sk, base));
        loop {
            if sh.stop.load(Relaxed) {
                return;
            }
            let next = g.compute(tb, &center);
            sh.calc.fetch_add(CANDS as u64, Relaxed);
            let keys = g.keys();
            if let Some(b) = (0..CANDS).find(|&b| filters.matches_key(keys[b])) {
                let s = scalar_plus(&sk, offset(base, b));
                if clamped(&s) {
                    found(&s, &h[32..64], keys[b], o, sh);
                }
                // new seed, so that keys found are unrelated
                continue 'seed;
            }
            base += 8 * CANDS as u64;
            center = next;
        }
    }
}

fn found(s: &[u8; 32], prefix: &[u8], key: u128, o: &Opts, sh: &Shared) {
    // the saved key always comes from dalek; this also checks our curve code
    let pk = EdwardsPoint::mul_base(&Scalar::from_bytes_mod_order(*s)).compress().to_bytes();
    if u128::from_be_bytes(pk[..16].try_into().unwrap()) != key {
        eprintln!("BUG: search produced a key that doesn't match its public key");
        std::process::abort();
    }
    let n = sh.found.fetch_add(1, Relaxed);
    if o.num > 0 {
        if n >= o.num {
            return;
        }
        if n + 1 == o.num {
            sh.stop.store(true, Relaxed);
        }
    }
    let addr = address(&pk);
    let mut expanded = [0u8; 64];
    expanded[..32].copy_from_slice(s);
    expanded[32..].copy_from_slice(prefix);
    match save(&o.dir, &addr, &expanded, &pk) {
        Ok(Saved::Ok) => {
            if o.print {
                println!("{addr}");
            }
        }
        Ok(Saved::Exists) => eprintln!("directory for {addr} already exists, skipped"),
        Err(e) => {
            eprintln!("ERROR: could not save key {addr}: {e}; stopping");
            sh.failed.store(true, Relaxed);
            sh.stop.store(true, Relaxed);
        }
    }
}

fn main() {
    let o = parse_args();
    let filters = Filters::new(&o.filters).unwrap_or_else(|e| fail(&e));
    if let Err(e) = std::fs::create_dir_all(&o.dir) {
        fail(&format!("could not create output directory \"{}\": {e}", o.dir.display()));
    }
    let tb = Tables::new();
    let avx2 = if std::env::var_os("MKP224O_NO_AVX2").is_some() { None } else { Avx2::detect() };
    let t4 = avx2.map(|a| Tables4::new(&tb, a));
    if !o.quiet {
        eprintln!(
            "{} filters, {} threads, {}",
            filters.len(),
            o.threads,
            if t4.is_some() { "avx2" } else { "scalar" }
        );
    }
    let sh = Shared::default();

    std::thread::scope(|scope| {
        for _ in 0..o.threads {
            scope.spawn(|| worker(&tb, t4.as_ref(), &filters, &o, &sh));
        }
        let start = Instant::now();
        let (mut last, mut last_calc, mut last_found, mut last_seeds) = (start, 0, 0, 0);
        while !sh.stop.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(100));
            let Some(every) = o.stats else { continue };
            let now = Instant::now();
            let secs = (now - last).as_secs_f64();
            if secs >= every.as_secs_f64() {
                let (calc, found, seeds) = (sh.calc.load(Relaxed), sh.found.load(Relaxed) as u64, sh.seeds.load(Relaxed));
                eprintln!(
                    ">calc/sec:{:.6}, succ/sec:{:.6}, rest/sec:{:.6}, elapsed:{:.6}sec",
                    (calc - last_calc) as f64 / secs,
                    (found - last_found) as f64 / secs,
                    (seeds - last_seeds) as f64 / secs,
                    (now - start).as_secs_f64()
                );
                (last, last_calc, last_found, last_seeds) = (now, calc, found, seeds);
            }
        }
    });
    if sh.failed.load(Relaxed) {
        exit(1);
    }
}
