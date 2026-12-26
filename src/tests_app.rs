use super::*;

#[test]
fn skip_all_escape_code_test() {
    assert_eq!(5, skip_all_escape_code(b"\x1b[42m@@@"));
    assert_eq!(10, skip_all_escape_code(b"\x1b[42m\x1b[33m@@@"));
    assert_eq!(0, skip_all_escape_code(b"\x1b[42@@@"));
}

#[test]
fn first_after_escape_test() {
    assert_eq!(Some(b'+'), first_after_escape(b"+abc"));
    assert_eq!(Some(b'+'), first_after_escape(b"\x1b[42m\x1b[33m+abc"));
    assert_eq!(None, first_after_escape(b"\x1b[42m"));
}

// TODO test index_of?

#[test]
fn skip_token_test() {
    assert_eq!(4, skip_token(b"abc\x1b"));
    assert_eq!(3, skip_token(b"abc\x1b["));
    assert_eq!(3, skip_token(b"abc"));
    assert_eq!(1, skip_token(b"\x1b"));
    assert_eq!(0, skip_token(b""));
}

#[test]
fn parse_line_number_test() {
    let test_ok = |ofs1, len1, ofs2, len2, input| {
        eprintln!("test_ok {}...", String::from_utf8_lossy(input));
        assert_eq!(
            Some(HunkHeader {
                minus_range: (ofs1, len1),
                plus_range: (ofs2, len2),
            }),
            parse_line_number(input)
        );
    };
    let test_fail = |input| {
        eprintln!("test_fail {}...", String::from_utf8_lossy(input));
        assert_eq!(None, parse_line_number(input));
    };
    test_ok(133, 6, 133, 8, b"@@ -133,6 +133,8 @@");
    test_ok(0, 0, 1, 1, b"@@ -0,0 +1 @@");
    test_ok(0, 0, 1, 1, b"  @@ -0,0 +1 @@");
    test_ok(0, 0, 1, 1, b"@@   -0,0 +1 @@");
    // last one wins
    test_ok(0, 2, 0, 3, b"@@@ -0,0 -0,2 +0,3 @@@");
    test_fail(b"@@-0,0 +1 @@");
    test_fail(b"@@ -0,0+1 @@");
    test_fail(b"@@ -0,0 +1@@");
    test_fail(b"@@ -0,0 +1 ");
    test_fail(b"-0,0 +1");
    test_fail(b"@@ 0,0 +1 @@");
    test_fail(b"@@ -0,0 1 @@");
    test_fail(b"@@@ -0,0 +0,2 +0,3 @@@");

    // overflow
    test_fail(b"@@ -0,0 +19999999999999999999 @@");

    // with escape code
    test_ok(0, 0, 1, 1, b"\x1b[42;43m@\x1b[42;43m@\x1b[42;43m \x1b[42;43m-\x1b[42;43m0\x1b[42;43m,\x1b[42;43m0\x1b[42;43m \x1b[42;43m+1 @@");
}

#[test]
fn test_width() {
    for (i, x) in WIDTH.iter().enumerate() {
        if x < &u64::max_value() {
            assert_eq!(format!("{}", x + 1).len(), i + 1);
        }
    }
    assert_eq!(0, width1(0, None));
    fn test(x: u64) {
        assert_eq!(format!("{}", x).len(), width1(x, None));
        for i in 0..5 {
            assert_eq!(
                format!("{}", x).len().max(i),
                width1(x, Some(LineNumberStyle::Fixed(i)))
            );
        }
    }
    for i in 1..=10000 {
        test(i);
    }
    test(9999999999);
    test(10000000000);
    test(14284238234);
    for i in 0..64 {
        test(1 << i);
    }
    test(u64::max_value());

    assert_eq!(
        "123:456".len(),
        HunkHeader::new((123, 5), (456, 9)).width(None)
    );
    assert_eq!(
        "1122: 456".len(),
        HunkHeader::new((123, 999), (456, 9)).width(None)
    );
    assert_eq!(
        "   :456".len(),
        HunkHeader::new((0, 0), (456, 9)).width(None)
    );
    assert_eq!(MAX_MARGIN, 2 * width1(u64::max_value(), None) + 1);

    // with fixed width
    assert_eq!(
        " 123: 456".len(),
        HunkHeader::new((123, 5), (456, 9)).width(Some(LineNumberStyle::Fixed(4)))
    );
    assert_eq!(
        "1122: 456".len(),
        HunkHeader::new((123, 999), (456, 9)).width(Some(LineNumberStyle::Fixed(4)))
    );
    assert_eq!(
        "    : 456".len(),
        HunkHeader::new((0, 0), (456, 9)).width(Some(LineNumberStyle::Fixed(4)))
    );
    assert_eq!(
        MAX_MARGIN,
        2 * width1(u64::max_value(), Some(LineNumberStyle::Fixed(4))) + 1
    );
}

#[test]
fn comment_indentation_is_not_highlighted() {
    let data = b"+// \t  code\n";
    let mut highlight = ColorSpec::new();
    highlight.set_bold(true);
    let mut out = termcolor::Buffer::ansi();
    let mut shared = std::iter::once((7, 11)).peekable();
    HunkBuffer::paint_line(
        data,
        &(0, data.len()),
        &ColorSpec::new(),
        &highlight,
        &mut shared,
        &mut out,
    )
    .unwrap();

    let rendered = std::str::from_utf8(out.as_slice()).unwrap();
    assert!(rendered.contains("\x1b[1m//\x1b[0m"), "{:?}", rendered);
    assert!(rendered.contains(" \t  code"));
}
