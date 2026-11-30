//! Zero-dependency O(1)-RAM Multi-GB Streaming File Encryption CLI for NIBBLX-512 v4.0.1 (`.mrf4`).
//!
//! Security defaults:
//! - Mandatory 256-bit Per-Chunk SIV AEAD (`EnterpriseSiv256` default, `--profile highsec|sovereign`).
//! - Strictly constant-time memory-hard KDF (`derive_key_memory_hard_ct`, 16 MiB, 4 passes) by default;
//!   `--kdf-hybrid` is explicit opt-in on encrypt, and `decrypt` REJECTS `kdf_flags == 0x0001`
//!   BEFORE running KDF unless `--allow-hybrid-kdf` is explicitly passed.
//! - Pre-allocation `.mrf4` DoS cap: `1 <= kdf_mib <= 1024`, `1 <= kdf_passes <= 64`, and
//!   normalized work-factor (`<= 4096` MiB-passes for P20 profiles, `<= 2560` for P32 SovereignMax).
//! - RAII `ZeroizingBuf` wipes all plaintext buffers on every exit path (including errors), and
//!   both `encrypt` and `decrypt` use atomic `.nibblx.tmp` rename.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::process;
use std::time::Instant;

use nibblx512::ct_ops;
use nibblx512::kdf;
use nibblx512::mrf4::{self, Mrf4Header, HEADER_LEN};
use nibblx512::{
    MorphicTag, Profile, StreamDecryptor, StreamEncryptor, CHUNK_SIZE, NONCE_LEN, TAG_LEN,
};

const DEFAULT_KDF_MIB: u16 = 16;
const DEFAULT_KDF_PASSES: u16 = 4;

/// RAII heap byte buffer that volatile-zeroizes its contents on Drop (including early error exits).
struct ZeroizingBuf(Vec<u8>);

impl ZeroizingBuf {
    fn new_zeroed(len: usize) -> Self {
        Self(vec![0u8; len])
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        &self.0
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl Drop for ZeroizingBuf {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_bytes(&mut self.0);
    }
}

#[cfg(windows)]
fn os_random_bytes(out: &mut [u8]) -> io::Result<()> {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut core::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    let status = unsafe {
        BCryptGenRandom(
            core::ptr::null_mut(),
            out.as_mut_ptr(),
            out.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::Other, "BCryptGenRandom failed"))
    }
}

#[cfg(unix)]
fn os_random_bytes(out: &mut [u8]) -> io::Result<()> {
    let mut f = File::open("/dev/urandom")?;
    f.read_exact(out)
}

/// Creates a CSPRNG-named temporary file (`<out>.nibblx.<16-hex>.tmp`) strictly via
/// `O_CREAT | O_EXCL` (`create_new(true)`) and `0o600` permissions on Unix so symlinks
/// are never followed, existing files are never clobbered, and other local users cannot read it.
fn create_secure_temp_file(out_path: &str) -> Result<(String, File), String> {
    let mut rnd = [0u8; 8];
    os_random_bytes(&mut rnd).map_err(|e| format!("CSPRNG temp-file error: {}", e))?;
    let mut hex = String::with_capacity(16);
    for b in rnd {
        hex.push_str(&format!("{:02x}", b));
    }
    let tmp_path = format!("{}.nibblx.{}.tmp", out_path, hex);

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(&tmp_path)
        .map_err(|e| format!("cannot create secure temp file '{}': {}", tmp_path, e))?;
    Ok((tmp_path, file))
}

fn write_frame<W: Write>(
    w: &mut W,
    data: &[u8],
    is_final: bool,
    tag: &MorphicTag,
) -> io::Result<()> {
    w.write_all(&(data.len() as u32).to_le_bytes())?;
    w.write_all(&[if is_final { 1u8 } else { 0u8 }])?;
    w.write_all(data)?;
    w.write_all(tag.as_bytes())
}

fn encrypt_file(
    in_path: &str,
    out_path: &str,
    password: &[u8],
    profile: Profile,
    hybrid_kdf: bool,
) -> Result<(), String> {
    let t0 = Instant::now();
    let file_len = fs::metadata(in_path)
        .map_err(|e| format!("cannot stat input: {}", e))?
        .len();

    let mut salt = [0u8; NONCE_LEN];
    let mut nonce = [0u8; NONCE_LEN];
    os_random_bytes(&mut salt).map_err(|e| format!("CSPRNG salt error: {}", e))?;
    os_random_bytes(&mut nonce).map_err(|e| format!("CSPRNG nonce error: {}", e))?;

    let kdf_flags = if hybrid_kdf {
        mrf4::KDF_FLAG_HYBRID
    } else {
        mrf4::KDF_FLAG_CT
    };
    let hdr_struct = Mrf4Header {
        profile,
        kdf_mib: DEFAULT_KDF_MIB,
        kdf_passes: DEFAULT_KDF_PASSES,
        kdf_flags,
        salt,
        nonce,
    };
    let header = hdr_struct
        .encode()
        .map_err(|e| format!("invalid .mrf4 header parameters: {}", e))?;

    let block_count = (DEFAULT_KDF_MIB as usize) * 16_384;
    let mut mem = vec![[0u64; 8]; block_count];
    let mut key = kdf::derive_key_memory_hard_for_profile(
        password,
        &salt,
        &mut mem,
        DEFAULT_KDF_PASSES as u32,
        profile,
        !hybrid_kdf,
    )
    .map_err(|e| format!("KDF failed: {}", e))?;
    drop(mem);

    let (tmp_path, tmp_file) = create_secure_temp_file(out_path)?;

    let result = (|| -> Result<(), String> {
        // Direct 64 KB File reads into RAII ZeroizingBuf (no BufReader 8 KB unzeroized plaintext heap buffer)
        let mut reader = File::open(in_path).map_err(|e| e.to_string())?;
        let mut writer = BufWriter::new(tmp_file);
        writer.write_all(&header).map_err(|e| e.to_string())?;

        let mut enc = StreamEncryptor::new(&key, &nonce, &header, profile);

        if file_len == 0 {
            let mut empty = [];
            let tag = enc
                .encrypt_next_chunk(&mut empty, true)
                .map_err(|e| e.to_string())?;
            write_frame(&mut writer, &empty, true, &tag).map_err(|e| e.to_string())?;
        } else {
            let mut remaining = file_len;
            let batch_bytes = (CHUNK_SIZE as u64) * 4;
            let mut b0 = ZeroizingBuf::new_zeroed(CHUNK_SIZE);
            let mut b1 = ZeroizingBuf::new_zeroed(CHUNK_SIZE);
            let mut b2 = ZeroizingBuf::new_zeroed(CHUNK_SIZE);
            let mut b3 = ZeroizingBuf::new_zeroed(CHUNK_SIZE);

            while remaining >= batch_bytes {
                reader
                    .read_exact(b0.as_mut_slice())
                    .map_err(|e| e.to_string())?;
                reader
                    .read_exact(b1.as_mut_slice())
                    .map_err(|e| e.to_string())?;
                reader
                    .read_exact(b2.as_mut_slice())
                    .map_err(|e| e.to_string())?;
                reader
                    .read_exact(b3.as_mut_slice())
                    .map_err(|e| e.to_string())?;

                let last_is_final = remaining == batch_bytes;
                let tags = enc
                    .encrypt_4_chunks(
                        [
                            b0.as_mut_slice(),
                            b1.as_mut_slice(),
                            b2.as_mut_slice(),
                            b3.as_mut_slice(),
                        ],
                        last_is_final,
                    )
                    .map_err(|e| e.to_string())?;

                write_frame(&mut writer, b0.as_slice(), false, &tags[0])
                    .map_err(|e| e.to_string())?;
                write_frame(&mut writer, b1.as_slice(), false, &tags[1])
                    .map_err(|e| e.to_string())?;
                write_frame(&mut writer, b2.as_slice(), false, &tags[2])
                    .map_err(|e| e.to_string())?;
                write_frame(&mut writer, b3.as_slice(), last_is_final, &tags[3])
                    .map_err(|e| e.to_string())?;

                remaining -= batch_bytes;
            }

            while remaining > 0 {
                let n = (remaining.min(CHUNK_SIZE as u64)) as usize;
                let is_final = remaining == (n as u64);
                reader
                    .read_exact(&mut b0.as_mut_slice()[..n])
                    .map_err(|e| e.to_string())?;
                let tag = enc
                    .encrypt_next_chunk(&mut b0.as_mut_slice()[..n], is_final)
                    .map_err(|e| e.to_string())?;
                write_frame(&mut writer, &b0.as_slice()[..n], is_final, &tag)
                    .map_err(|e| e.to_string())?;
                remaining -= n as u64;
            }
        }

        let master = enc.finish().map_err(|e| e.to_string())?;
        writer
            .write_all(master.as_bytes())
            .map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        Ok(())
    })();

    ct_ops::secure_zeroize_bytes(&mut key);

    match result {
        Ok(()) => {
            fs::rename(&tmp_path, out_path).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                format!("atomic rename failed: {}", e)
            })?;
            let secs = t0.elapsed().as_secs_f64();
            println!(
                "[NIBBLX-512 v{}] Encrypted {} bytes -> {} ({:?}, {}) in {:.3}s ({:.1} MB/s incl. KDF+IO)",
                env!("CARGO_PKG_VERSION"),
                file_len,
                out_path,
                profile,
                if hybrid_kdf { "Hybrid-KDF" } else { "CT-KDF" },
                secs,
                (file_len as f64) / (1024.0 * 1024.0) / secs.max(1e-6)
            );
            Ok(())
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

fn read_tag<R: Read>(r: &mut R) -> io::Result<MorphicTag> {
    let mut t = [0u8; TAG_LEN];
    r.read_exact(&mut t)?;
    Ok(MorphicTag::Siv256(t))
}

fn decrypt_file(
    in_path: &str,
    out_path: &str,
    password: &[u8],
    allow_hybrid_kdf: bool,
) -> Result<(), String> {
    let t0 = Instant::now();
    let mut reader = BufReader::new(File::open(in_path).map_err(|e| e.to_string())?);

    let mut header = [0u8; HEADER_LEN];
    reader
        .read_exact(&mut header)
        .map_err(|_| "truncated or invalid .mrf4 header".to_string())?;

    let hdr = Mrf4Header::parse_and_validate(&header, allow_hybrid_kdf).map_err(|_| {
        if &header[0..8] != mrf4::MAGIC {
            "invalid magic bytes (not a NIBBLX-512 v4.0 .mrf4 file)".to_string()
        } else if u16::from_le_bytes([header[14], header[15]]) == mrf4::KDF_FLAG_HYBRID
            && !allow_hybrid_kdf
        {
            "REJECTED: .mrf4 file requests Hybrid-KDF (kdf_flags=0x0001); pass --allow-hybrid-kdf explicitly to allow".to_string()
        } else {
            "REJECTED: invalid profile, reserved KDF flags, or KDF DoS cap exceeded".to_string()
        }
    })?;

    let block_count = (hdr.kdf_mib as usize) * 16_384;
    let mut mem = vec![[0u64; 8]; block_count];
    let mut key = kdf::derive_key_memory_hard_for_profile(
        password,
        &hdr.salt,
        &mut mem,
        hdr.kdf_passes as u32,
        hdr.profile,
        hdr.is_ct_kdf(),
    )
    .map_err(|e| format!("KDF failed: {}", e))?;
    drop(mem);

    let (tmp_path, mut writer) = create_secure_temp_file(out_path)?;

    let result = (|| -> Result<u64, String> {
        // Direct 64 KB File writes into O_EXCL 0o600 temp file (no BufWriter 8 KB unzeroized plaintext buffer)
        let mut dec = StreamDecryptor::new(&key, &hdr.nonce, &header, hdr.profile);

        // RAII ZeroizingBuf guarantees all 256 KB of decrypted chunks are wiped even on early error exit
        let mut bufs: [ZeroizingBuf; 4] = [
            ZeroizingBuf::new_zeroed(CHUNK_SIZE),
            ZeroizingBuf::new_zeroed(CHUNK_SIZE),
            ZeroizingBuf::new_zeroed(CHUNK_SIZE),
            ZeroizingBuf::new_zeroed(CHUNK_SIZE),
        ];
        let mut tags = [MorphicTag::Siv256([0u8; TAG_LEN]); 4];
        let mut queued = 0usize;
        let mut total_out = 0u64;

        loop {
            let mut len_b = [0u8; 4];
            let mut flag_b = [0u8; 1];
            reader
                .read_exact(&mut len_b)
                .map_err(|_| "unexpected EOF reading chunk length".to_string())?;
            reader
                .read_exact(&mut flag_b)
                .map_err(|_| "unexpected EOF reading chunk flag".to_string())?;
            let chunk_len = u32::from_le_bytes(len_b) as usize;
            let is_final = match flag_b[0] {
                0 => false,
                1 => true,
                _ => return Err("invalid chunk final flag".to_string()),
            };
            if chunk_len > CHUNK_SIZE {
                return Err("chunk length exceeds 64 KB limit".to_string());
            }

            if chunk_len == CHUNK_SIZE && !is_final {
                reader
                    .read_exact(bufs[queued].as_mut_slice())
                    .map_err(|_| "unexpected EOF reading chunk payload".to_string())?;
                tags[queued] = read_tag(&mut reader)
                    .map_err(|_| "unexpected EOF reading chunk tag".to_string())?;
                queued += 1;

                if queued == 4 {
                    let (left, right) = bufs.split_at_mut(2);
                    let (b0, b1) = left.split_at_mut(1);
                    let (b2, b3) = right.split_at_mut(1);
                    dec.decrypt_4_chunks(
                        [
                            b0[0].as_mut_slice(),
                            b1[0].as_mut_slice(),
                            b2[0].as_mut_slice(),
                            b3[0].as_mut_slice(),
                        ],
                        false,
                        &tags,
                    )
                    .map_err(|_| {
                        "AUTHENTICATION FAILED: chunk batch tampered or wrong password".to_string()
                    })?;
                    for b in &bufs {
                        writer.write_all(b.as_slice()).map_err(|e| e.to_string())?;
                        total_out += CHUNK_SIZE as u64;
                    }
                    queued = 0;
                }
            } else {
                for q in 0..queued {
                    dec.decrypt_next_chunk(bufs[q].as_mut_slice(), false, &tags[q])
                        .map_err(|_| {
                            "AUTHENTICATION FAILED: chunk tampered or wrong password".to_string()
                        })?;
                    writer
                        .write_all(bufs[q].as_slice())
                        .map_err(|e| e.to_string())?;
                    total_out += CHUNK_SIZE as u64;
                }
                queued = 0;

                let mut tail = ZeroizingBuf::new_zeroed(chunk_len);
                reader
                    .read_exact(tail.as_mut_slice())
                    .map_err(|_| "unexpected EOF reading final chunk payload".to_string())?;
                let tag = read_tag(&mut reader)
                    .map_err(|_| "unexpected EOF reading final chunk tag".to_string())?;
                dec.decrypt_next_chunk(tail.as_mut_slice(), is_final, &tag)
                    .map_err(|_| {
                        "AUTHENTICATION FAILED: chunk tampered or wrong password".to_string()
                    })?;
                writer
                    .write_all(tail.as_slice())
                    .map_err(|e| e.to_string())?;
                total_out += chunk_len as u64;

                if is_final {
                    break;
                }
            }
        }

        let master_tag =
            read_tag(&mut reader).map_err(|_| "unexpected EOF reading Master Tag".to_string())?;
        let mut extra = [0u8; 1];
        if reader.read(&mut extra).map_err(|e| e.to_string())? != 0 {
            return Err("AUTHENTICATION FAILED: trailing bytes after Master Tag".to_string());
        }

        dec.finish_and_verify(&master_tag).map_err(|_| {
            "AUTHENTICATION FAILED: Master Tag mismatch (truncation/reordering detected)"
                .to_string()
        })?;

        writer.flush().map_err(|e| e.to_string())?;
        Ok(total_out)
    })();

    ct_ops::secure_zeroize_bytes(&mut key);

    match result {
        Ok(total_out) => {
            fs::rename(&tmp_path, out_path).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                format!("atomic rename failed: {}", e)
            })?;
            let secs = t0.elapsed().as_secs_f64();
            println!(
                "[NIBBLX-512 v{}] Decrypted & verified {} bytes -> {} ({:?}) in {:.3}s ({:.1} MB/s incl. KDF+IO)",
                env!("CARGO_PKG_VERSION"),
                total_out,
                out_path,
                hdr.profile,
                secs,
                (total_out as f64) / (1024.0 * 1024.0) / secs.max(1e-6)
            );
            Ok(())
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

fn read_password(pass_stdin: bool, positional_pw: Option<String>) -> Result<Vec<u8>, String> {
    if pass_stdin {
        let mut line = String::new();
        io::stdin()
            .lock()
            .read_line(&mut line)
            .map_err(|e| format!("failed to read password from stdin: {}", e))?;
        while line.ends_with('\n') || line.ends_with('\r') {
            line.pop();
        }
        if line.is_empty() {
            return Err("empty password read from stdin".to_string());
        }
        return Ok(line.into_bytes());
    }
    if let Ok(env_pw) = env::var("NIBBLX_PASS") {
        if !env_pw.is_empty() {
            return Ok(env_pw.into_bytes());
        }
    }
    if let Some(pw) = positional_pw {
        eprintln!("WARNING: Passing password on the command line exposes it in process lists; prefer --pass-stdin or NIBBLX_PASS.");
        return Ok(pw.into_bytes());
    }
    Err("no password provided: pass --pass-stdin, set NIBBLX_PASS, or supply <password>".to_string())
}

fn usage() {
    eprintln!(
        "NIBBLX-512 v{} Sovereign Streaming CLI (.mrf4)\n\
         Usage:\n\
           NIBBLX_PASS=\"...\" nibblx_cli encrypt <in> <out.mrf4> [--profile enterprise|highsec|sovereign] [--kdf-hybrid] [--pass-stdin]\n\
           NIBBLX_PASS=\"...\" nibblx_cli decrypt <in.mrf4> <out> [--allow-hybrid-kdf] [--pass-stdin]",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        usage();
        process::exit(2);
    }

    let cmd = args[1].as_str();
    let in_path = args[2].as_str();
    let out_path = args[3].as_str();

    let mut pass_stdin = false;
    let mut hybrid_kdf = false;
    let mut allow_hybrid_kdf = false;
    let mut profile = Profile::EnterpriseSiv256;
    let mut positional_pw: Option<String> = None;

    let mut i = 4usize;
    while i < args.len() {
        match args[i].as_str() {
            "--pass-stdin" => pass_stdin = true,
            "--kdf-hybrid" => hybrid_kdf = true,
            "--allow-hybrid-kdf" => allow_hybrid_kdf = true,
            "--profile" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --profile requires a value (enterprise|highsec|sovereign)");
                    process::exit(2);
                }
                profile = match args[i].as_str() {
                    "enterprise" => Profile::EnterpriseSiv256,
                    "highsec" => Profile::HighSecSiv256,
                    "sovereign" => Profile::SovereignMax256,
                    other => {
                        eprintln!("Error: unknown profile '{}'", other);
                        process::exit(2);
                    }
                };
            }
            arg if arg.starts_with("--") => {
                eprintln!("Error: unknown option '{}'", arg);
                process::exit(2);
            }
            pw => {
                if positional_pw.is_none() {
                    positional_pw = Some(pw.to_string());
                } else {
                    usage();
                    process::exit(2);
                }
            }
        }
        i += 1;
    }

    let mut password = match read_password(pass_stdin, positional_pw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Error: {}", e);
            process::exit(2);
        }
    };

    let res = match cmd {
        "encrypt" => encrypt_file(in_path, out_path, &password, profile, hybrid_kdf),
        "decrypt" => decrypt_file(in_path, out_path, &password, allow_hybrid_kdf),
        _ => {
            usage();
            ct_ops::secure_zeroize_bytes(&mut password);
            process::exit(2);
        }
    };

    ct_ops::secure_zeroize_bytes(&mut password);

    if let Err(e) = res {
        eprintln!("Error: {}", e);
        process::exit(1);
    }
}
