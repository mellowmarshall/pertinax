use super::*;
use std::io::Cursor;

struct TimeoutReader;

impl Read for TimeoutReader {
    fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::new(ErrorKind::WouldBlock, "idle timeout"))
    }
}

#[test]
fn http_parser_validates_headers_keepalive_and_idle_close() {
    let raw = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}";
    let mut cur = Cursor::new(&raw[..]);
    let mut left = Vec::new();
    let req = read_http_req(&mut cur, &mut left).unwrap().unwrap();
    assert_eq!((req.method.as_str(), req.path.as_str(), req.keep_alive), ("POST", "/v1/chat/completions", true));
    assert_eq!(req.body, b"{}");

    let raw10 = b"GET /health HTTP/1.0\r\n\r\n";
    let mut cur10 = Cursor::new(&raw10[..]);
    let req10 = read_http_req(&mut cur10, &mut Vec::new()).unwrap().unwrap();
    assert!(!req10.keep_alive);

    let signed = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: +2\r\n\r\n{}";
    assert!(read_http_req(&mut Cursor::new(&signed[..]), &mut Vec::new()).is_err());

    let conflict = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}";
    assert!(read_http_req(&mut Cursor::new(&conflict[..]), &mut Vec::new()).is_err());

    let chunked = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    assert!(read_http_req(&mut Cursor::new(&chunked[..]), &mut Vec::new()).is_err());

    assert!(read_http_req(&mut TimeoutReader, &mut Vec::new()).unwrap().is_none());
}

#[test]
fn chat_request_validation_enforces_message_role_and_char_limits() {
    let ok = ChatReq { model: None, messages: vec![ChatMsg { role: "user".into(), content: "click save".into() }], max_tokens: 32 };
    assert!(validate_chat_req(&ok));

    let empty = ChatReq { model: None, messages: vec![], max_tokens: 32 };
    assert!(!validate_chat_req(&empty));

    let bad_role = ChatReq { model: None, messages: vec![ChatMsg { role: "".into(), content: "hi".into() }], max_tokens: 32 };
    assert!(!validate_chat_req(&bad_role));

    let long_role = ChatReq { model: None, messages: vec![ChatMsg { role: "r".repeat(33), content: "hi".into() }], max_tokens: 32 };
    assert!(!validate_chat_req(&long_role));

    let too_big = ChatReq { model: None, messages: vec![ChatMsg { role: "user".into(), content: "あ".repeat(MAX_TOTAL_CHARS + 1) }], max_tokens: 32 };
    assert!(!validate_chat_req(&too_big));
}
