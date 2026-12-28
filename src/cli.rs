//! Command line, matching mkp224o's options.

use std::path::PathBuf;
use std::time::Duration;

pub const USAGE: &str = "\
Usage: mkp224o-rs FILTER [FILTER...] [OPTION]
       mkp224o-rs -f FILTERFILE [OPTION]
Options:
  -f FILTERFILE         read filters from file, one per line (# and // start comments)
  -D                    deduplicate filters (always done; accepted for compatibility)
  -q                    do not print diagnostic output to stderr
  -x                    do not print onion names
  -v                    print more diagnostic data
  -o FILENAME           output onion names to file (append)
  -O FILENAME           output onion names to file (overwrite)
  -F                    include directory names in onion names output
  -d DIRNAME            output directory
  -t NUMTHREADS         number of threads (default: all CPUs)
  -j NUMTHREADS         same as -t
  -n NUMKEYS            stop after NUMKEYS keys (default: 0, unlimited)
  -N NUMWORDS           number of filters in a row per address (default: 1)
  -s                    print statistics every 10 seconds
  -S SECONDS            print statistics every SECONDS seconds
  -T                    do not reset statistics counters when printing
  -y                    output keys as YAML instead of key folders
  -Y [FILENAME [host.onion]]
                        read YAML keys (from stdin if no file) into key folders
      --rawyaml         raw (unprefixed) public/secret keys for -y/-Y
      --regex           treat filters as regular expressions, anchored at the start
      --gpu             search on the GPU (OpenCL) instead of the CPU; not with
                        --regex or a passphrase
  -p PASSPHRASE         derive keys from a passphrase (same keys as mkp224o -p)
  -P                    same as -p, but takes the passphrase from the PASSPHRASE
                        environment variable
      --checkpoint FILE load/save progress of passphrase search in FILE
      --skipnear        after a key, move on to the next passphrase seed; safer
      --warnnear        mark keys found near another one from the same seed
  -B, -z, -Z            accepted for compatibility, do nothing
  -h, --help, --usage   print this help
  -V, --version         print version";

pub struct Opts {
    pub filters: Vec<String>,
    pub dir: PathBuf,
    pub dir_in_names: bool,
    pub num: usize,
    /// 0: all CPUs
    pub threads: usize,
    pub words: usize,
    pub stats: Option<Duration>,
    pub stats_total: bool,
    pub quiet: bool,
    pub verbose: bool,
    pub print: bool,
    /// (file, overwrite)
    pub outfile: Option<(PathBuf, bool)>,
    pub yaml_out: bool,
    /// (input file, only this address)
    pub yaml_in: Option<(Option<PathBuf>, Option<String>)>,
    pub raw_yaml: bool,
    pub regex: bool,
    pub gpu: bool,
    pub passphrase: Option<String>,
    pub checkpoint: Option<PathBuf>,
    pub skipnear: bool,
    pub warnnear: bool,
}

pub enum Cmd {
    Run(Opts),
    Help,
    Version,
}

fn read_filter_file(path: &str) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("failed to load filter file \"{path}\": {e}"))?;
    // trim also handles Windows line endings
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"))
        .map(String::from)
        .collect())
}

pub fn parse(args: Vec<String>) -> Result<Cmd, String> {
    let mut o = Opts {
        filters: Vec::new(),
        dir: PathBuf::from("."),
        dir_in_names: false,
        num: 0,
        threads: 0,
        words: 1,
        stats: None,
        stats_total: false,
        quiet: false,
        verbose: false,
        print: true,
        outfile: None,
        yaml_out: false,
        yaml_in: None,
        raw_yaml: false,
        regex: false,
        gpu: false,
        passphrase: None,
        checkpoint: None,
        skipnear: false,
        warnnear: false,
    };
    let mut it = args.into_iter().peekable();
    let mut rest_are_filters = false;
    fn value(flag: &str, it: &mut dyn Iterator<Item = String>) -> Result<String, String> {
        it.next().ok_or_else(|| format!("{flag} needs a value"))
    }
    fn number(flag: &str, s: String) -> Result<u64, String> {
        s.parse().map_err(|_| format!("{flag}: \"{s}\" is not a number"))
    }

    while let Some(arg) = it.next() {
        if rest_are_filters || !arg.starts_with('-') {
            o.filters.push(arg);
            continue;
        }
        if arg == "-" || arg == "--" {
            rest_are_filters = true;
            continue;
        }
        if let Some(long) = arg.strip_prefix("--") {
            match long {
                "help" | "usage" => return Ok(Cmd::Help),
                "version" => return Ok(Cmd::Version),
                "rawyaml" => o.raw_yaml = true,
                "regex" => o.regex = true,
                "gpu" => o.gpu = true,
                "checkpoint" => o.checkpoint = Some(PathBuf::from(value("--checkpoint", &mut it)?)),
                "skipnear" => (o.skipnear, o.warnnear) = (true, false),
                "warnnear" => (o.warnnear, o.skipnear) = (true, false),
                _ => return Err(format!("unrecognised argument: {arg}")),
            }
            continue;
        }
        // short options can be combined, like -qx; options with a value take the next argument
        for ch in arg[1..].chars() {
            match ch {
                'h' => return Ok(Cmd::Help),
                'V' => return Ok(Cmd::Version),
                'f' => o.filters.extend(read_filter_file(&value("-f", &mut it)?)?),
                'D' | 'B' | 'z' | 'Z' => {}
                'q' => o.quiet = true,
                'x' => o.print = false,
                'v' => o.verbose = true,
                'o' => o.outfile = Some((PathBuf::from(value("-o", &mut it)?), false)),
                'O' => o.outfile = Some((PathBuf::from(value("-O", &mut it)?), true)),
                'F' => o.dir_in_names = true,
                'd' => o.dir = PathBuf::from(value("-d", &mut it)?),
                't' | 'j' => o.threads = number("-t", value("-t", &mut it)?)? as usize,
                'n' => o.num = number("-n", value("-n", &mut it)?)? as usize,
                'N' => o.words = number("-N", value("-N", &mut it)?)? as usize,
                's' => o.stats = Some(Duration::from_secs(10)),
                'S' => {
                    let s = number("-S", value("-S", &mut it)?)?;
                    o.stats = (s > 0).then(|| Duration::from_secs(s));
                }
                'T' => o.stats_total = true,
                'y' => o.yaml_out = true,
                'Y' => {
                    // optional file, then optional address; an empty file name means stdin
                    let mut next = || it.next_if(|a| !a.starts_with('-'));
                    let file = next().filter(|f| !f.is_empty()).map(PathBuf::from);
                    let host = next().filter(|h| !h.is_empty());
                    if host.as_ref().is_some_and(|h| h.len() != 62) {
                        return Err("bad onion argument length".into());
                    }
                    o.yaml_in = Some((file, host));
                }
                'p' => o.passphrase = Some(value("-p", &mut it)?),
                'P' => {
                    o.passphrase = Some(
                        std::env::var("PASSPHRASE")
                            .map_err(|_| "store passphrase in PASSPHRASE environment variable".to_string())?,
                    )
                }
                _ => return Err(format!("unrecognised argument: -{ch}")),
            }
        }
    }

    if o.yaml_in.is_some() && o.yaml_out {
        return Err("both -y and -Y does not make sense".into());
    }
    if o.raw_yaml && o.yaml_in.is_none() && !o.yaml_out {
        return Err("--rawyaml requires either -y or -Y to do anything".into());
    }
    if o.checkpoint.is_some() && o.passphrase.is_none() {
        return Err("--checkpoint requires passphrase".into());
    }
    if o.gpu && o.regex {
        return Err("--gpu does not support --regex".into());
    }
    if o.gpu && o.passphrase.is_some() {
        return Err("--gpu does not support passphrase mode".into());
    }
    if o.yaml_out && !o.print {
        return Err("nil output with yaml mode does not make sense".into());
    }
    if o.words == 0 {
        return Err("-N must be at least 1".into());
    }
    if o.filters.is_empty() && o.yaml_in.is_none() {
        return Err(USAGE.into());
    }
    Ok(Cmd::Run(o))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(args: &[&str]) -> Result<Opts, String> {
        match parse(args.iter().map(|s| s.to_string()).collect())? {
            Cmd::Run(o) => Ok(o),
            _ => Err("not a run".into()),
        }
    }

    #[test]
    fn combined_and_value_options() {
        let o = run(&["-qxd", "out", "-n", "3", "neko", "-N", "2", "abc"]).unwrap();
        assert!(o.quiet && !o.print);
        assert_eq!(o.dir, PathBuf::from("out"));
        assert_eq!((o.num, o.words), (3, 2));
        assert_eq!(o.filters, vec!["neko", "abc"]);
        let o = run(&["-O", "f.txt", "-F", "--", "-notanoption"]).unwrap();
        assert_eq!(o.outfile, Some((PathBuf::from("f.txt"), true)));
        assert!(o.dir_in_names);
        assert_eq!(o.filters, vec!["-notanoption"]);
    }

    #[test]
    fn yaml_input_arguments() {
        let host = "skaskalkwc7cpibmizqyac44dg4j4up6dgxftrcnautnkbf5hfz6ctid.onion";
        let o = run(&["-Y", "keys.yaml", host, "-d", "out"]).unwrap();
        assert_eq!(o.yaml_in, Some((Some(PathBuf::from("keys.yaml")), Some(host.to_string()))));
        assert_eq!(o.dir, PathBuf::from("out"));
        let o = run(&["-Y", "-d", "out"]).unwrap();
        assert_eq!(o.yaml_in, Some((None, None)));
        assert!(run(&["-Y", "f", "short.onion"]).is_err());
    }

    #[test]
    fn rejected_combinations() {
        assert!(run(&["-y", "-Y"]).is_err());
        assert!(run(&["--rawyaml", "neko"]).is_err());
        assert!(run(&["--checkpoint", "cp", "neko"]).is_err());
        assert!(run(&["-y", "-x", "neko"]).is_err());
        assert!(run(&["-N", "0", "neko"]).is_err());
        assert!(run(&["--gpu", "--regex", "ne+ko"]).is_err());
        assert!(run(&["--gpu", "-p", "pw", "neko"]).is_err());
        assert!(run(&["--gpu", "-N", "2", "neko"]).unwrap().gpu);
        assert!(run(&[]).is_err());
        assert!(run(&["-k", "neko"]).is_err());
        let o = run(&["--skipnear", "--warnnear", "-p", "pw", "neko"]).unwrap();
        assert!(o.warnnear && !o.skipnear, "last one wins, as in mkp224o");
    }
}
