//! Zero-dependency PNG encoder (8-bit RGB and 16-bit grayscale) using zlib stored blocks.
//! Fast, exact, and requires zero external crates.

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

fn zlib_compress_stored(raw: &[u8]) -> Vec<u8> {
    let max_block = 65535usize;
    let blocks = (raw.len() + max_block - 1) / max_block;
    let mut out = Vec::with_capacity(2 + raw.len() + blocks * 5 + 4);
    // Zlib header (CM=8 deflate, CINFO=7 32K window, FCHECK valid)
    out.push(0x78);
    out.push(0x01);

    if raw.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        let mut offset = 0;
        while offset < raw.len() {
            let len = (raw.len() - offset).min(max_block);
            let is_final = offset + len >= raw.len();
            out.push(if is_final { 0x01 } else { 0x00 });
            let l16 = len as u16;
            let nl16 = !l16;
            out.extend_from_slice(&l16.to_le_bytes());
            out.extend_from_slice(&nl16.to_le_bytes());
            out.extend_from_slice(&raw[offset..offset + len]);
            offset += len;
        }
    }

    let adler = adler32(raw);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_png_raw(w: u32, h: u32, bit_depth: u8, color_type: u8, raw_scanlines: &[u8]) -> Vec<u8> {
    let z = zlib_compress_stored(raw_scanlines);
    let mut out = Vec::with_capacity(64 + z.len());
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    ihdr[10] = 0; // deflate
    ihdr[11] = 0; // adaptive filtering
    ihdr[12] = 0; // non-interlaced
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &z);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

/// Encode 8-bit RGB (`w * h * 3` bytes) into a PNG byte buffer.
pub fn encode_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let row_bytes = w as usize * 3;
    let mut raw = Vec::with_capacity((row_bytes + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0); // Filter type 0 (None)
        raw.extend_from_slice(&rgb[y * row_bytes..(y + 1) * row_bytes]);
    }
    encode_png_raw(w, h, 8, 2, &raw)
}

/// Encode 8-bit grayscale (`w * h` bytes) into a PNG byte buffer.
pub fn encode_gray8(w: u32, h: u32, gray: &[u8]) -> Vec<u8> {
    let row_bytes = w as usize;
    let mut raw = Vec::with_capacity((row_bytes + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        raw.extend_from_slice(&gray[y * row_bytes..(y + 1) * row_bytes]);
    }
    encode_png_raw(w, h, 8, 0, &raw)
}

/// Encode 16-bit grayscale (`w * h` u16 values) into a PNG byte buffer.
pub fn encode_gray16(w: u32, h: u32, gray: &[u16]) -> Vec<u8> {
    let row_px = w as usize;
    let mut raw = Vec::with_capacity((row_px * 2 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        for &v in &gray[y * row_px..(y + 1) * row_px] {
            raw.extend_from_slice(&v.to_be_bytes());
        }
    }
    encode_png_raw(w, h, 16, 0, &raw)
}
