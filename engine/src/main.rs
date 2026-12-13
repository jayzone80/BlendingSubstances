use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use bsub_engine::cache::GraphSession;
use bsub_engine::dsl::{format_dsl, parse_dsl};
use bsub_engine::{export_pbr_to_dir, spec_to_json};

fn usage() {
    eprintln!(
        "Usage:\n  bsub <file.bsub> [-o <out_dir>] [--prefix <name>] [--res N] [--bench]\n  bsub --format <file.bsub>\n  bsub --ast-json <file.bsub>"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return;
    }

    if args[0] == "--format" && args.len() >= 2 {
        let src = fs::read_to_string(&args[1]).unwrap_or_else(|e| {
            eprintln!("error reading '{}': {e}", args[1]);
            process::exit(1);
        });
        let spec = parse_dsl(&src).unwrap_or_else(|e| {
            eprintln!("parse error: {e}");
            process::exit(1);
        });
        print!("{}", format_dsl(&spec));
        return;
    }

    if args[0] == "--ast-json" && args.len() >= 2 {
        let src = fs::read_to_string(&args[1]).unwrap_or_else(|e| {
            eprintln!("error reading '{}': {e}", args[1]);
            process::exit(1);
        });
        let spec = parse_dsl(&src).unwrap_or_else(|e| {
            eprintln!("parse error: {e}");
            process::exit(1);
        });
        println!("{}", spec_to_json(&spec));
        return;
    }

    let input = PathBuf::from(&args[0]);
    let mut out_dir: Option<PathBuf> = None;
    let mut prefix: Option<String> = None;
    let mut res_override: Option<usize> = None;
    let mut bench = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).unwrap_or_else(|| {
                    eprintln!("missing value for -o");
                    process::exit(1);
                })));
            }
            "--prefix" => {
                i += 1;
                prefix = Some(args.get(i).cloned().unwrap_or_else(|| {
                    eprintln!("missing value for --prefix");
                    process::exit(1);
                }));
            }
            "--res" | "--size" => {
                i += 1;
                let s = args.get(i).unwrap_or_else(|| {
                    eprintln!("missing value for --res");
                    process::exit(1);
                });
                res_override = Some(s.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --res '{s}'");
                    process::exit(1);
                }));
            }
            "--bench" => bench = true,
            other => {
                eprintln!("unknown argument '{other}'");
                usage();
                process::exit(1);
            }
        }
        i += 1;
    }

    let src = fs::read_to_string(&input).unwrap_or_else(|e| {
        eprintln!("error reading '{}': {e}", input.display());
        process::exit(1);
    });
    let spec = parse_dsl(&src).unwrap_or_else(|e| {
        eprintln!("parse error: {e}");
        process::exit(1);
    });

    let mut sess = GraphSession::new();
    let stats = if let Some(dir) = out_dir {
        let pfx = prefix.unwrap_or_else(|| spec.name.clone());
        export_pbr_to_dir(&mut sess, &spec, res_override, &dir, &pfx).unwrap_or_else(|e| {
            eprintln!("export error: {e}");
            process::exit(1);
        })
    } else {
        sess.eval(&spec, res_override).unwrap_or_else(|e| {
            eprintln!("eval error: {e}");
            process::exit(1);
        })
    };

    println!(
        "{} ({}x{}): {}/{} nodes evaluated in {:.2} ms | seam_a={:.2}x seam_n={:.2}x seam_h={:.2}x",
        spec.name,
        stats.width,
        stats.height,
        stats.evaluated_nodes,
        stats.total_nodes,
        stats.elapsed_ms,
        stats.seam_albedo,
        stats.seam_normal,
        stats.seam_height
    );

    if bench {
        // Test layout-only edit (0 nodes) and downstream roughness tweak
        let s_cached = sess.eval(&spec, res_override).unwrap();
        println!(
            "  cache hit (no change): {}/{} nodes evaluated in {:.3} ms",
            s_cached.evaluated_nodes, s_cached.total_nodes, s_cached.elapsed_ms
        );
        let tweaked_src = src.replace("out=0.62..0.82", "out=0.55..0.78");
        if tweaked_src != src {
            let spec2 = parse_dsl(&tweaked_src).unwrap();
            let s_warm = sess.eval(&spec2, res_override).unwrap();
            println!(
                "  warm downstream edit:  {}/{} nodes evaluated in {:.2} ms",
                s_warm.evaluated_nodes, s_warm.total_nodes, s_warm.elapsed_ms
            );
        }
    }
}
