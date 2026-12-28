<p align="center">
  <img src="assets/banner.svg" alt="vanitor: vanity .onion addresses at 4.5 billion keys per second" width="100%">
</p>

<p align="center">
  <a href="https://crates.io/crates/vanitor"><img src="https://img.shields.io/crates/v/vanitor?logo=rust" alt="crates.io"></a>
  <img src="https://img.shields.io/badge/Rust-2024-b7410e?logo=rust" alt="Rust 2024">
  <img src="https://img.shields.io/badge/CPU-AVX2%20%7C%20NEON-6f42c1" alt="AVX2, NEON">
  <img src="https://img.shields.io/badge/GPU-OpenCL-6f42c1" alt="OpenCL">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="MIT OR Apache-2.0">
</p>

**vanitor** finds Tor v3 onion addresses that start with the name you choose:
`shop…`, `myname…`, `vanitor…`. It runs on your GPU at billions of keys per second,
or on every CPU core with AVX2 or NEON. It's a drop-in replacement for
[mkp224o](https://github.com/cathugger/mkp224o): same options, same key files, and the
same keys from the same passphrase.

The address in the banner took 6 seconds:

```text
$ vanitor --gpu -n 1 vanitor
filters:
	vanitor
in total, 1 filter
using GPU NVIDIA GeForce RTX 5070 (245760 work-items)
vanitorl3ufs6mah6etk4ntv56f6qaopacm4cenwdcpfs5jf6yk43fid.onion
```

## Why vanitor

- **⚡ 65× faster than mkp224o on the same PC.** About 4.5 billion keys per second on
  an RTX 5070, 225 million on a 20-core CPU.
- **🧮 Paired search.** Each candidate costs about half the field math of the classic
  method, on both CPU and GPU (see [How it works](#how-it-works)).
- **🔐 Every hit is double-checked.** Each match is recomputed with
  [curve25519-dalek](https://github.com/dalek-cryptography/curve25519-dalek) before it
  is saved, and the GPU never sees a secret key.
- **🎲 Keys are unrelated.** Every found key starts from its own fresh random seed.
- **🧰 Everything mkp224o does.** Multiple filters, filter files, regex filters, `-N`
  multi-word addresses, passphrase mode with checkpoints, YAML import and export,
  statistics, and a clean stop on Ctrl+C.

## Speed

Measured on one desktop PC (Intel Core Ultra 7 265KF with 20 cores, NVIDIA RTX 5070):

| Engine | Keys per second | |
|---|---:|---|
| mkp224o (upstream search) | 62 – 71 million | 1× |
| vanitor, CPU (AVX2, 20 threads) | 225 – 228 million | ~3.4× |
| **vanitor, GPU (`--gpu`)** | **4.4 – 4.5 billion** | **~65×** |

Every extra character makes the search 32× longer. Average time to find one address:

| Prefix length | mkp224o | vanitor CPU | vanitor GPU |
|---|---:|---:|---:|
| 6 characters | 16 s | 5 s | **< 1 s** |
| 7 characters | 9 min | 2.5 min | **8 s** |
| 8 characters | 4.6 h | 1.4 h | **4 min** |
| 9 characters | 6 days | 1.8 days | **2.2 h** |
| 10 characters | 6.5 months | 2 months | **3 days** |

These are averages. A single search can finish much sooner or take a few times longer.

## Quick start

Install it with a package manager:

```sh
# macOS (Apple Silicon) and Linux, with Homebrew
brew install h4nz4/tap/vanitor

# Windows, with Scoop
scoop bucket add h4nz4 https://github.com/h4nz4/scoop-bucket
scoop install h4nz4/vanitor

# anywhere with Rust
cargo install vanitor
```

Or download the binary for your system from
[Releases](https://github.com/h4nz4/vanitor/releases/latest):

| System | File |
|---|---|
| Windows x64 | `vanitor-…-windows-x64.zip` |
| Linux x64 | `vanitor-…-linux-x64.tar.gz` |
| macOS Apple Silicon | `vanitor-…-macos-arm64.tar.gz` |

The CPU engine uses AVX2 automatically when the processor has it, and NEON on Apple Silicon
and other 64-bit ARM. For `--gpu`, you need a GPU driver with OpenCL (NVIDIA, AMD and Intel
drivers include it, and so does macOS).

**Older CPUs work too.** Without AVX2 (Intel before 2013's Haswell, AMD before 2015's
Excavator), vanitor picks its plain 64-bit engine on its own, from the same binary. Any
64-bit x86 processor will do, back to the Core 2 era; it's just slower per core. `--gpu`
doesn't depend on the CPU at all.

The downloaded binaries aren't code-signed, so your system may warn the first time
(Homebrew and Scoop installs don't get this warning):

- **macOS** refuses to open it ("cannot be verified"). Remove the download flag once:
  `xattr -d com.apple.quarantine vanitor`
- **Windows** may show a SmartScreen warning. Choose *More info* → *Run anyway*.

Every release lists SHA-256 checksums in `SHA256SUMS.txt`, so you can check that your
download wasn't altered.

Or build it yourself with [Rust](https://rustup.rs):

```sh
git clone https://github.com/h4nz4/vanitor
cd vanitor
cargo build --release    # the binary is target/release/vanitor
```

Then:

```sh
# one address starting with "shop", on the GPU, saved under ./keys
vanitor --gpu -n 1 -d keys shop

# several names at once, until you stop it, with statistics every 10 seconds
vanitor --gpu -s -d keys shop store market

# on the CPU instead
vanitor -n 1 -d keys shop

# all options
vanitor --help
```

Addresses use the base32 alphabet: the letters `a`–`z` and the digits `2`–`7`.

## Using a generated address

Each address gets a folder with the three files Tor expects:

```text
keys/vanitorl3ufs6mah6etk4ntv56f6qaopacm4cenwdcpfs5jf6yk43fid.onion/
├── hostname
├── hs_ed25519_public_key
└── hs_ed25519_secret_key
```

Point Tor at the folder in your `torrc`:

```text
HiddenServiceDir /var/lib/tor/vanitor/
HiddenServicePort 80 127.0.0.1:8080
```

Copy the three files into that `HiddenServiceDir` and restart Tor. Make sure the folder
is readable only by the user Tor runs as.

> **Keep `hs_ed25519_secret_key` private.** Whoever has that file controls the address.
> vanitor creates it on your machine from your operating system's random generator, and
> it never leaves your computer.

## Options at a glance

| Option | What it does |
|---|---|
| `--gpu` | search on the GPU (OpenCL) |
| `-n N` | stop after N keys |
| `-d DIR` | where to write the key folders |
| `-f FILE` | read filters from a file, one per line |
| `-N N` | addresses that start with N filters in a row, e.g. `-N 2 ab cd` finds `abcd…` or `cdab…` |
| `--regex` | filters are regular expressions (CPU only) |
| `-y` / `-Y` | write keys as YAML / import YAML keys into folders |
| `-p PASS` | derive keys from a passphrase, compatible with `mkp224o -p` (CPU only) |
| `-s`, `-S SECS` | print statistics |
| `-t N` | number of CPU threads (default: all) |

The options are the same as mkp224o's, so existing scripts keep working.

## How it works

An onion address is the public key encoded in base32, so a vanity address means finding
a key whose public key starts with the right bits. The standard method computes
neighbouring keys P + Q, P + 2Q, … and needs one expensive field inversion per key,
shared across a batch.

vanitor computes keys in **pairs**, P + iQ and P − iQ. With
t = d·x₁y₁·x₂y₂, the two y-coordinates are

```text
y(P + Q) = (y₁y₂ + x₁x₂) / (1 − t)
y(P − Q) = (y₁y₂ − x₁x₂) / (1 + t)
```

so one inversion of (1 − t)(1 + t) gives both. Montgomery's trick batches that inversion
over hundreds of pairs, which cuts the work per key roughly in half.

- **CPU:** a scalar engine on 51-bit limbs (fiat-crypto), and an AVX2 or NEON engine
  that computes four candidates at once.
- **GPU:** each of about 250,000 work-items walks its own 513-candidate stretch per
  launch, on ed25519-donna's 32-bit field arithmetic. A 4096-entry prefix table in local
  memory rejects almost every candidate in one lookup. The GPU reports only the rare
  hits; the CPU recomputes each one and runs the full filter check.

## About this project

vanitor comes out of independent personal research into how Tor v3 onion addresses and
their Ed25519 keys work, and how fast vanity addresses can be found on today's hardware.

- It is not affiliated with, endorsed by, or connected to the Tor Project.
- The author does not run, host or endorse any onion service. The addresses in this
  README were generated only as examples and are not in use.
- The software only creates keys on your own computer. What you do with them, and with any
  service you run, is your own responsibility.

## Credits

- [mkp224o](https://github.com/cathugger/mkp224o) by cathugger (CC0): the original
  generator. vanitor follows its options, key formats and passphrase scheme.
- [ed25519-donna](https://github.com/floodyberry/ed25519-donna) by Andrew Moon (public
  domain): the field arithmetic in the GPU kernel.
- [curve25519-dalek](https://github.com/dalek-cryptography/curve25519-dalek) and
  [fiat-crypto](https://github.com/mit-plv/fiat-crypto): key checks and the CPU field
  arithmetic.

## License

Licensed under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
