use std::fs;

fn main() {
    println!("cargo:rerun-if-env-changed=AIMEE_ALLOW_LOW_MEM_BUILD");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_MATRIX");

    // Guard against OOM when accidentally running `cargo build --features matrix` on a 4C4G VPS.
    let matrix_enabled = std::env::var_os("CARGO_FEATURE_MATRIX").is_some();
    let allow_low_mem = std::env::var("AIMEE_ALLOW_LOW_MEM_BUILD")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if cfg!(target_os = "linux") && matrix_enabled && !allow_low_mem {
        if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
            if let Some(mem_kb) = parse_mem_total_kb(&meminfo) {
                const MIN_MEM_KB: u64 = 5_500_000;
                if mem_kb < MIN_MEM_KB {
                    panic!(
                        "Refusing to compile `aimee-gateway` with `--features matrix` on a low-memory Linux host ({} MB RAM < 5500 MB) to prevent OOM. Build offline on your dev machine or CI and deploy the prebuilt binary. Set AIMEE_ALLOW_LOW_MEM_BUILD=1 to override.",
                        mem_kb / 1024
                    );
                }
            }
        }
    }
}

fn parse_mem_total_kb(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb_str = rest.split_whitespace().next()?;
            return kb_str.parse::<u64>().ok();
        }
    }
    None
}
