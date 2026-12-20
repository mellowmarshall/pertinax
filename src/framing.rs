use std::io::{self, BufRead};

#[derive(Debug, PartialEq)]
pub enum Line {
    Text(String),
    Oversize,
}

pub fn read_line_bounded<R: BufRead>(r: &mut R, max: usize) -> io::Result<Option<Line>> {
    let mut buf: Vec<u8> = Vec::new();
    let mut oversize = false;
    let mut any = false;
    loop {
        let chunk = r.fill_buf()?;
        if chunk.is_empty() {
            if !any {
                return Ok(None);
            }
            break;
        }
        any = true;
        let (take, done) = match chunk.iter().position(|b| *b == b'\n') {
            Some(i) => (i + 1, true),
            None => (chunk.len(), false),
        };
        if !oversize {
            let body = if done { &chunk[..take - 1] } else { &chunk[..take] };
            if buf.len() + body.len() > max {
                oversize = true;
                buf = Vec::new();
            } else {
                buf.extend_from_slice(body);
            }
        }
        r.consume(take);
        if done {
            break;
        }
    }
    if oversize {
        return Ok(Some(Line::Oversize));
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    Ok(Some(Line::Text(String::from_utf8_lossy(&buf).into_owned())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_lines_skip_oversize_and_resync() {
        let data = format!("ok\n{}\nnext\r\nlast", "x".repeat(100));
        let mut r = io::BufReader::with_capacity(8, data.as_bytes());
        assert_eq!(read_line_bounded(&mut r, 10).unwrap(), Some(Line::Text("ok".into())));
        assert_eq!(read_line_bounded(&mut r, 10).unwrap(), Some(Line::Oversize));
        assert_eq!(read_line_bounded(&mut r, 10).unwrap(), Some(Line::Text("next".into())));
        assert_eq!(read_line_bounded(&mut r, 10).unwrap(), Some(Line::Text("last".into())));
        assert_eq!(read_line_bounded(&mut r, 10).unwrap(), None);
    }
}
