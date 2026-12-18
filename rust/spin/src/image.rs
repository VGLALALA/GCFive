//! Grey images: 8-bit levels held as `f32` (0 to 255).

use std::path::Path;

use crate::SpinError;

#[derive(Debug, Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Gray {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h],
        }
    }

    pub fn from_u8(w: usize, h: usize, px: &[u8]) -> Result<Self, SpinError> {
        if px.len() != w * h {
            return Err(SpinError::Input(format!(
                "{w}x{h} image needs {} bytes, got {}",
                w * h,
                px.len()
            )));
        }
        Ok(Self {
            w,
            h,
            data: px.iter().map(|&v| f32::from(v)).collect(),
        })
    }

    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }

    /// Bilinear sample; pixel centres are at integer coordinates. `None` outside the image.
    pub fn sample(&self, x: f64, y: f64) -> Option<f64> {
        if !(x >= 0.0 && y >= 0.0 && x < (self.w - 1) as f64 && y < (self.h - 1) as f64) {
            return None;
        }
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let p = |dx: usize, dy: usize| f64::from(self.at(x0 + dx, y0 + dy));
        Some(
            (p(0, 0) * (1.0 - fx) + p(1, 0) * fx) * (1.0 - fy)
                + (p(0, 1) * (1.0 - fx) + p(1, 1) * fx) * fy,
        )
    }

    /// Read a PNG; colour is averaged to grey, 16-bit is reduced to 8-bit.
    pub fn load_png(path: &Path) -> Result<Self, SpinError> {
        let err = |m: String| SpinError::Input(format!("{}: {m}", path.display()));
        let file = std::fs::File::open(path).map_err(|e| err(e.to_string()))?;
        let mut dec = png::Decoder::new(std::io::BufReader::new(file));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = dec.read_info().map_err(|e| err(e.to_string()))?;
        let mut buf = vec![0; reader.output_buffer_size()];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| err(e.to_string()))?;
        let n = info.color_type.samples();
        let colour = if n >= 3 { 3 } else { 1 };
        let data = buf[..info.buffer_size()]
            .chunks_exact(n)
            .map(|p| p[..colour].iter().map(|&v| f32::from(v)).sum::<f32>() / colour as f32)
            .collect();
        Ok(Self {
            w: info.width as usize,
            h: info.height as usize,
            data,
        })
    }

    pub fn save_png(&self, path: &Path) -> Result<(), SpinError> {
        let err = |m: String| SpinError::Input(format!("{}: {m}", path.display()));
        let file = std::fs::File::create(path).map_err(|e| err(e.to_string()))?;
        let mut enc =
            png::Encoder::new(std::io::BufWriter::new(file), self.w as u32, self.h as u32);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        let px: Vec<u8> = self
            .data
            .iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        enc.write_header()
            .and_then(|mut w| w.write_image_data(&px))
            .map_err(|e| err(e.to_string()))
    }
}
